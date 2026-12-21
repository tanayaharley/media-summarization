"""SQS worker and Lambda handler against simulated AWS."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("AWS_ACCESS_KEY_ID", "testing")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "testing")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

import boto3
from moto import mock_aws

import abstractive.transformer as transformer
from aws import lambda_handler, sqs_worker

TEXT = "The council approved the new budget on Monday. It funds roads, schools and parks. " * 3


@mock_aws
def test_worker_drains_queue_and_isolates_failures(monkeypatch):
    sqs, s3 = boto3.client("sqs", "us-east-1"), boto3.client("s3", "us-east-1")
    s3.create_bucket(Bucket="out")
    url = sqs.create_queue(QueueName="q")["QueueUrl"]
    monkeypatch.setattr(sqs_worker, "QUEUE_URL", url)
    monkeypatch.setattr(sqs_worker, "RESULTS_BUCKET", "out")
    monkeypatch.setattr(sqs_worker, "POLL_SECONDS", 0)
    for body in [{"input": TEXT, "mode": "extractive"}] * 12 + [{"input": ""}]:
        sqs.send_message(QueueUrl=url, MessageBody=json.dumps(body))
    stats = sqs_worker.SQSWorker().run()
    assert (stats.total_succeeded, stats.total_failed) == (12, 1)
    assert s3.list_objects_v2(Bucket="out")["KeyCount"] == 12


def test_lambda_reports_only_failed_records():
    records = [{"messageId": "ok", "body": json.dumps({"input": TEXT, "mode": "extractive"})},
               {"messageId": "bad", "body": json.dumps({"input": ""})}]
    assert lambda_handler.handler({"Records": records}, None) == {
        "batchItemFailures": [{"itemIdentifier": "bad"}]}


def test_api_gateway_validation():
    assert lambda_handler.handler({"httpMethod": "POST", "body": "{}"}, None)["statusCode"] == 400


def test_model_failure_is_not_hidden(monkeypatch):
    def broken():
        raise RuntimeError("model unavailable")
    monkeypatch.setattr(transformer, "_get_model", broken)
    with pytest.raises(RuntimeError):
        transformer.TransformerAbstractiveSummarizer().summarize(TEXT)


def test_long_raw_text_is_accepted():
    from summarize import load_input
    long_text = "A pasted article sentence. " * 500
    assert load_input(long_text) == (long_text, "document")
    assert load_input(long_text + ".txt")[1] == "document"


@mock_aws
def test_lambda_retries_when_result_cannot_be_saved(monkeypatch):
    monkeypatch.setenv("RESULTS_BUCKET", "missing-bucket")
    record = {"messageId": "m", "body": json.dumps({"input": TEXT, "mode": "extractive"})}
    assert lambda_handler.handler({"Records": [record]}, None) == {
        "batchItemFailures": [{"itemIdentifier": "m"}]}
