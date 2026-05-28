"""
SQS Batch Worker
Polls an SQS queue and processes summarization jobs in parallel.
Designed for batch runs of 10,000+ items as described in the research paper.

Architecture:
  - Pulls messages in configurable batch sizes (up to 10 per SQS ReceiveMessage call)
  - Processes each batch in a ThreadPoolExecutor for parallelism
  - Deletes successfully processed messages from the queue
  - Leaves failed messages in-queue for automatic DLQ routing after max receives
  - Writes results to S3 at s3://{RESULTS_BUCKET}/results/{message_id}.json
  - Emits per-batch metrics to CloudWatch

Environment variables:
  QUEUE_URL         : SQS queue URL (required)
  RESULTS_BUCKET    : S3 bucket for output (required)
  BATCH_SIZE        : Messages per SQS receive call (default: 10, max: 10)
  MAX_WORKERS       : ThreadPoolExecutor parallelism (default: 4)
  VISIBILITY_TIMEOUT: SQS visibility timeout in seconds (default: 300)
  AWS_REGION        : AWS region (default: us-east-1)
"""

import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Optional

import boto3
from botocore.exceptions import ClientError

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from summarize import run_pipeline

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

# ------------------------------------------------------------------ #
# Configuration                                                        #
# ------------------------------------------------------------------ #

QUEUE_URL = os.getenv("QUEUE_URL", "")
RESULTS_BUCKET = os.getenv("RESULTS_BUCKET", "")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 10))
MAX_WORKERS = int(os.getenv("MAX_WORKERS", 4))
VISIBILITY_TIMEOUT = int(os.getenv("VISIBILITY_TIMEOUT", 300))
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# Exponential backoff for empty-queue polling
_INITIAL_WAIT = 2
_MAX_WAIT = 60
_BACKOFF_MULTIPLIER = 2


# ------------------------------------------------------------------ #
# Data structures                                                      #
# ------------------------------------------------------------------ #

@dataclass
class BatchStats:
    total_processed: int = 0
    total_succeeded: int = 0
    total_failed: int = 0
    total_batches: int = 0
    elapsed_seconds: float = 0.0
    errors: list = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        if self.total_processed == 0:
            return 0.0
        return round(self.total_succeeded / self.total_processed, 4)

    def log_summary(self):
        logger.info(
            f"Batch run complete — "
            f"processed={self.total_processed}, "
            f"succeeded={self.total_succeeded}, "
            f"failed={self.total_failed}, "
            f"success_rate={self.success_rate:.1%}, "
            f"elapsed={self.elapsed_seconds:.1f}s"
        )


# ------------------------------------------------------------------ #
# SQS Worker                                                          #
# ------------------------------------------------------------------ #

class SQSWorker:
    """
    Long-running SQS consumer that processes summarization jobs in parallel.

    Usage:
        worker = SQSWorker()
        stats = worker.run(max_messages=10000)   # process up to 10k messages
    """

    def __init__(self):
        self._sqs = boto3.client("sqs", region_name=AWS_REGION)
        self._s3 = boto3.client("s3", region_name=AWS_REGION)
        self._cloudwatch = boto3.client("cloudwatch", region_name=AWS_REGION)

    def run(self, max_messages: Optional[int] = None) -> BatchStats:
        """
        Poll and process messages until the queue is empty or max_messages reached.

        Args:
            max_messages: Stop after processing this many messages. None = unlimited.

        Returns:
            BatchStats with run summary.
        """
        if not QUEUE_URL:
            raise EnvironmentError("QUEUE_URL environment variable is not set.")
        if not RESULTS_BUCKET:
            raise EnvironmentError("RESULTS_BUCKET environment variable is not set.")

        stats = BatchStats()
        start_time = time.time()
        wait_seconds = _INITIAL_WAIT
        processed_this_run = 0

        logger.info(
            f"SQS Worker starting. Queue: {QUEUE_URL} | "
            f"Batch size: {BATCH_SIZE} | Workers: {MAX_WORKERS}"
        )

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            while True:
                if max_messages and processed_this_run >= max_messages:
                    logger.info(f"Reached max_messages limit ({max_messages}). Stopping.")
                    break

                messages = self._receive_messages()

                if not messages:
                    logger.debug(f"Queue empty. Backing off {wait_seconds}s.")
                    time.sleep(wait_seconds)
                    wait_seconds = min(wait_seconds * _BACKOFF_MULTIPLIER, _MAX_WAIT)
                    continue

                # Reset backoff on successful receive
                wait_seconds = _INITIAL_WAIT

                logger.info(f"Received {len(messages)} messages. Processing in parallel.")
                futures = {
                    executor.submit(self._process_message, msg): msg
                    for msg in messages
                }

                to_delete = []
                for future in as_completed(futures):
                    msg = futures[future]
                    message_id = msg["MessageId"]
                    try:
                        future.result()
                        to_delete.append(msg)
                        stats.total_succeeded += 1
                        logger.debug(f"[{message_id}] ✓ Success")
                    except Exception as exc:
                        stats.total_failed += 1
                        stats.errors.append({"message_id": message_id, "error": str(exc)})
                        logger.error(f"[{message_id}] ✗ Failed: {exc}")
                        # Do NOT delete — SQS will redeliver up to maxReceiveCount,
                        # then route to the DLQ automatically.

                if to_delete:
                    self._delete_messages(to_delete)

                batch_count = len(messages)
                processed_this_run += batch_count
                stats.total_processed += batch_count
                stats.total_batches += 1

                self._emit_cloudwatch_metrics(stats)

        stats.elapsed_seconds = round(time.time() - start_time, 2)
        stats.log_summary()
        return stats

    # ------------------------------------------------------------------ #
    # Message processing                                                   #
    # ------------------------------------------------------------------ #

    def _process_message(self, message: dict) -> None:
        """
        Parse a single SQS message and run the summarization pipeline.
        Writes the result JSON to S3.
        Raises on any failure so the caller can track it.
        """
        message_id = message["MessageId"]
        body = json.loads(message["Body"])

        input_text = body.get("input", "").strip()
        if not input_text:
            raise ValueError("Message body missing 'input' field.")

        mode = body.get("mode", "auto")
        evaluate = bool(body.get("evaluate", False))

        result = run_pipeline(
            input_source=input_text,
            mode=mode,
            evaluate=evaluate,
        )
        result["message_id"] = message_id

        self._write_result_to_s3(message_id, result)

    # ------------------------------------------------------------------ #
    # SQS operations                                                       #
    # ------------------------------------------------------------------ #

    def _receive_messages(self) -> list[dict]:
        try:
            response = self._sqs.receive_message(
                QueueUrl=QUEUE_URL,
                MaxNumberOfMessages=min(BATCH_SIZE, 10),
                VisibilityTimeout=VISIBILITY_TIMEOUT,
                WaitTimeSeconds=10,  # Long polling — reduces empty-receive API calls
            )
            return response.get("Messages", [])
        except ClientError as exc:
            logger.error(f"SQS ReceiveMessage failed: {exc}")
            return []

    def _delete_messages(self, messages: list[dict]) -> None:
        """Batch-delete successfully processed messages."""
        entries = [
            {"Id": msg["MessageId"], "ReceiptHandle": msg["ReceiptHandle"]}
            for msg in messages
        ]
        try:
            response = self._sqs.delete_message_batch(
                QueueUrl=QUEUE_URL,
                Entries=entries,
            )
            failed = response.get("Failed", [])
            if failed:
                logger.warning(f"Failed to delete {len(failed)} messages: {failed}")
        except ClientError as exc:
            logger.error(f"SQS DeleteMessageBatch failed: {exc}")

    # ------------------------------------------------------------------ #
    # S3 output                                                            #
    # ------------------------------------------------------------------ #

    def _write_result_to_s3(self, message_id: str, result: dict) -> None:
        key = f"results/{message_id}.json"
        self._s3.put_object(
            Bucket=RESULTS_BUCKET,
            Key=key,
            Body=json.dumps(result, indent=2),
            ContentType="application/json",
        )
        logger.debug(f"Result written: s3://{RESULTS_BUCKET}/{key}")

    # ------------------------------------------------------------------ #
    # CloudWatch metrics                                                   #
    # ------------------------------------------------------------------ #

    def _emit_cloudwatch_metrics(self, stats: BatchStats) -> None:
        """Push batch progress metrics to CloudWatch (best-effort)."""
        try:
            self._cloudwatch.put_metric_data(
                Namespace="MediaSummarization",
                MetricData=[
                    {
                        "MetricName": "MessagesProcessed",
                        "Value": stats.total_processed,
                        "Unit": "Count",
                    },
                    {
                        "MetricName": "MessagesFailed",
                        "Value": stats.total_failed,
                        "Unit": "Count",
                    },
                    {
                        "MetricName": "SuccessRate",
                        "Value": stats.success_rate * 100,
                        "Unit": "Percent",
                    },
                ],
            )
        except Exception as exc:
            logger.debug(f"CloudWatch emit failed (non-critical): {exc}")


# ------------------------------------------------------------------ #
# CLI entry point                                                      #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SQS Batch Worker for Media Summarization")
    parser.add_argument("--max-messages", type=int, default=None,
                        help="Stop after processing this many messages.")
    args = parser.parse_args()

    worker = SQSWorker()
    worker.run(max_messages=args.max_messages)
