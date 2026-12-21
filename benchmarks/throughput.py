"""Push a batch through the real SQS worker against simulated AWS (moto):

    python -m benchmarks.throughput --items 10000

Exercises queueing, parallel processing, S3 writes, and failure isolation. It runs in
extractive mode on one machine, so it says nothing about Lambda or BART throughput.
"""
import argparse
import json
import logging
import os
from pathlib import Path

os.environ.update(AWS_ACCESS_KEY_ID="testing", AWS_SECRET_ACCESS_KEY="testing",
                  AWS_DEFAULT_REGION="us-east-1", AWS_REGION="us-east-1", POLL_SECONDS="0",
                  RESULTS_BUCKET="results-test", QUEUE_URL="set-below")

import boto3
from moto import mock_aws

from aws import sqs_worker
from benchmarks.data_loader import load_articles

ROUND = 1000


@mock_aws
def main(items, bad):
    logging.disable(logging.ERROR)
    sqs, s3 = boto3.client("sqs"), boto3.client("s3")
    s3.create_bucket(Bucket="results-test")
    sqs_worker.QUEUE_URL = sqs.create_queue(QueueName="jobs")["QueueUrl"]
    texts = load_articles(items - bad)["article"].tolist() + [""] * bad
    # Queue in rounds: moto rescans the whole queue on every read, so one huge
    # backlog would mostly measure the simulator.
    ok = failed = seconds = 0
    for start in range(0, items, ROUND):
        for i in range(start, min(start + ROUND, items), 10):
            sqs.send_message_batch(QueueUrl=sqs_worker.QUEUE_URL, Entries=[
                {"Id": str(j), "MessageBody": json.dumps({"input": t, "mode": "extractive"})}
                for j, t in enumerate(texts[i:i + 10])])
        stats = sqs_worker.SQSWorker().run()
        ok, failed = ok + stats.total_succeeded, failed + stats.total_failed
        seconds += stats.elapsed_seconds
    written = sum(p["KeyCount"] for p in s3.get_paginator("list_objects_v2").paginate(Bucket="results-test"))
    report = {"items": items, "malformed_items_injected": bad, "succeeded": ok,
              "failed": failed, "results_in_s3": written,
              "elapsed_seconds": round(seconds, 1),
              "items_per_second": round(items / seconds, 1)}
    (Path(__file__).parent / "results" / "throughput.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=10000)
    parser.add_argument("--malformed", type=int, default=20)
    args = parser.parse_args()
    main(args.items, args.malformed)
