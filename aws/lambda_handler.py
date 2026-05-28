"""
AWS Lambda Handler
Entry point for serverless invocation via API Gateway or direct Lambda invoke.

Supports two invocation patterns:
  1. API Gateway proxy event  — triggered by HTTP POST /summarize
  2. Direct Lambda event      — triggered by SQS worker or Step Functions

Both patterns call the same run_pipeline() core and return a consistent
response structure.
"""

import json
import logging
import os
import sys

# Lambda execution environment has the deployment package at /var/task
sys.path.insert(0, "/var/task")

from summarize import run_pipeline

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def handler(event: dict, context) -> dict:
    """
    Lambda handler function.

    AWS Lambda passes `event` and `context` automatically.
    `context` provides request ID, remaining time, etc.
    """
    logger.info(f"Lambda invoked. Request ID: {getattr(context, 'aws_request_id', 'local')}")
    logger.info(f"Event keys: {list(event.keys())}")

    # --- Detect invocation pattern ---
    if "httpMethod" in event or "requestContext" in event:
        return _handle_api_gateway(event)
    elif "Records" in event:
        # SQS batch trigger — delegate to SQS worker logic
        return _handle_sqs_records(event)
    else:
        # Direct invoke
        return _handle_direct(event)


# ------------------------------------------------------------------ #
# Invocation pattern handlers                                          #
# ------------------------------------------------------------------ #

def _handle_api_gateway(event: dict) -> dict:
    """Handle API Gateway proxy integration."""
    try:
        body = json.loads(event.get("body") or "{}")
    except json.JSONDecodeError:
        return _api_response(400, {"error": "Invalid JSON in request body."})

    input_text = body.get("input", "").strip()
    if not input_text:
        return _api_response(400, {"error": "Field 'input' is required."})

    mode = body.get("mode", "auto")
    evaluate = bool(body.get("evaluate", False))

    try:
        result = run_pipeline(
            input_source=input_text,
            mode=mode,
            evaluate=evaluate,
        )
        return _api_response(200, result)
    except ValueError as exc:
        return _api_response(422, {"error": str(exc)})
    except Exception as exc:
        logger.exception(f"Pipeline error in Lambda: {exc}")
        return _api_response(500, {"error": "Summarization failed."})


def _handle_sqs_records(event: dict) -> dict:
    """
    Process SQS message records delivered directly to Lambda.
    Each record contains a JSON body with an 'input' field.

    Returns a partial failure response so Lambda can re-queue
    failed messages automatically (requires reportBatchItemFailures).
    """
    batch_item_failures = []

    for record in event.get("Records", []):
        message_id = record.get("messageId", "unknown")
        try:
            body = json.loads(record["body"])
            input_text = body.get("input", "").strip()
            mode = body.get("mode", "auto")

            if not input_text:
                raise ValueError("Empty 'input' in SQS message.")

            result = run_pipeline(input_source=input_text, mode=mode)
            logger.info(f"[{message_id}] Summarized successfully. Method: {result['method']}")

            # Optionally write result to S3
            _write_to_s3(message_id, result)

        except Exception as exc:
            logger.error(f"[{message_id}] Processing failed: {exc}")
            batch_item_failures.append({"itemIdentifier": message_id})

    return {"batchItemFailures": batch_item_failures}


def _handle_direct(event: dict) -> dict:
    """Handle direct Lambda invocations (e.g., from Step Functions)."""
    input_text = event.get("input", "").strip()
    if not input_text:
        return {"error": "Field 'input' is required."}

    mode = event.get("mode", "auto")
    evaluate = bool(event.get("evaluate", False))

    try:
        return run_pipeline(
            input_source=input_text,
            mode=mode,
            evaluate=evaluate,
        )
    except Exception as exc:
        logger.exception(f"Direct invocation failed: {exc}")
        return {"error": str(exc)}


# ------------------------------------------------------------------ #
# Helpers                                                              #
# ------------------------------------------------------------------ #

def _api_response(status_code: int, body: dict) -> dict:
    """Format a standard API Gateway proxy response."""
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",
        },
        "body": json.dumps(body),
    }


def _write_to_s3(message_id: str, result: dict) -> None:
    """
    Persist summarization result to S3.
    Bucket name read from RESULTS_BUCKET environment variable.
    """
    bucket = os.getenv("RESULTS_BUCKET")
    if not bucket:
        logger.debug("RESULTS_BUCKET not set. Skipping S3 write.")
        return

    try:
        import boto3
        s3 = boto3.client("s3")
        key = f"results/{message_id}.json"
        s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=json.dumps(result),
            ContentType="application/json",
        )
        logger.info(f"Result written to s3://{bucket}/{key}")
    except Exception as exc:
        logger.warning(f"S3 write failed for {message_id}: {exc}")
