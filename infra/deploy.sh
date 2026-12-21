#!/bin/bash
# Build the image, push it to ECR, and create or update the stack. Run from the repo root.
set -euo pipefail
REGION="${AWS_REGION:-us-east-1}"
STACK=media-summarization
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGISTRY="$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"
IMAGE="$REGISTRY/$STACK:$(date +%Y%m%d%H%M%S)"

aws ecr describe-repositories --repository-names "$STACK" --region "$REGION" >/dev/null 2>&1 \
  || aws ecr create-repository --repository-name "$STACK" --region "$REGION" >/dev/null
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$REGISTRY"
# Lambda rejects the multi-manifest images BuildKit makes when provenance is on
docker build --platform linux/arm64 --provenance=false -f Dockerfile.lambda -t "$IMAGE" .
docker push "$IMAGE"
aws cloudformation deploy --region "$REGION" --stack-name "$STACK" \
  --template-file infra/template.yaml --capabilities CAPABILITY_IAM \
  --parameter-overrides ImageUri="$IMAGE"
aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" \
  --query 'Stacks[0].Outputs' --output table
