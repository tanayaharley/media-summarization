#!/bin/bash
# Delete the stack and container images to stop charges. The results bucket is kept.
set -euo pipefail
REGION="${AWS_REGION:-us-east-1}"
aws cloudformation delete-stack --region "$REGION" --stack-name media-summarization
aws cloudformation wait stack-delete-complete --region "$REGION" --stack-name media-summarization
aws ecr delete-repository --region "$REGION" --repository-name media-summarization --force >/dev/null
echo "Removed. The S3 results bucket was kept; its files expire after 14 days."
