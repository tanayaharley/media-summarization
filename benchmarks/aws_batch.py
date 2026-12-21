"""Send articles through the deployed stack and time them:

    python -m benchmarks.aws_batch --items 20 --mode hybrid

Start small. Real AWS charges apply.
"""
import argparse
import json
import time
import uuid
from pathlib import Path

import boto3

from benchmarks.data_loader import load_articles


def main(items, mode, region, timeout):
    stack = boto3.client("cloudformation", region).describe_stacks(StackName="media-summarization")
    out = {o["OutputKey"]: o["OutputValue"] for o in stack["Stacks"][0]["Outputs"]}
    sqs, s3 = boto3.client("sqs", region), boto3.client("s3", region)
    pending = set()
    start = time.time()
    texts = load_articles(items)["article"].tolist()
    for i in range(0, items, 10):
        # At most 10 messages and 256 KB per call; CNN/DailyMail articles are ~5 KB
        response = sqs.send_message_batch(QueueUrl=out["QueueUrl"], Entries=[
            {"Id": uuid.uuid4().hex, "MessageBody": json.dumps({"input": t, "mode": mode})}
            for t in texts[i:i + 10]])
        if response.get("Failed"):
            raise RuntimeError(response["Failed"])
        pending |= {f"results/{m['MessageId']}.json" for m in response["Successful"]}
    while pending and time.time() - start < timeout:
        time.sleep(5)
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=out["Bucket"], Prefix="results/"):
            pending -= {o["Key"] for o in page.get("Contents", [])}
        print(f"{items - len(pending)}/{items} done after {time.time() - start:.0f}s", flush=True)
    seconds = time.time() - start
    report = {"items": items, "mode": mode, "completed": items - len(pending),
              "elapsed_seconds": round(seconds, 1), "items_per_second": round((items - len(pending)) / seconds, 2)}
    path = Path(__file__).parent / "results" / f"aws_{mode}_{items}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=20)
    parser.add_argument("--mode", default="hybrid", choices=["extractive", "hybrid", "auto"])
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--timeout", type=int, default=1800)
    a = parser.parse_args()
    main(a.items, a.mode, a.region, a.timeout)
