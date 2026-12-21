#!/bin/bash
# ============================================================
# deploy.sh — Package and deploy to AWS Lambda
# ============================================================
# NOTE: this zip path only fits Lambda's 250 MB limit for an extractive-only build.
#       For the hybrid / BART modes, build Dockerfile.lambda and deploy the image.
# Usage:
#   ./deploy.sh                  # deploy to default function name
#   ./deploy.sh my-function      # deploy to a specific Lambda function
# ============================================================

set -euo pipefail

FUNCTION_NAME="${1:-media-summarization-pipeline}"
PACKAGE_DIR="lambda_package"
PACKAGE_ZIP="lambda_package.zip"
PYTHON_VERSION="python3.11"

echo "▶ Building Lambda deployment package for: $FUNCTION_NAME"

# ── 1. Clean previous build ────────────────────────────────
rm -rf "$PACKAGE_DIR" "$PACKAGE_ZIP"
mkdir -p "$PACKAGE_DIR"

# ── 2. Install production dependencies into package dir ────
echo "▶ Installing dependencies..."
pip install -r requirements.txt \
    --target "$PACKAGE_DIR" \
    --platform manylinux2014_x86_64 \
    --python-version 3.11 \
    --only-binary=:all: \
    --no-deps \
    --quiet

# ── 3. Copy source code ────────────────────────────────────
echo "▶ Copying source files..."
cp summarize.py router.py "$PACKAGE_DIR/"
cp -r extractive abstractive api aws utils eval "$PACKAGE_DIR/"

# ── 4. Remove unnecessary files to reduce package size ─────
echo "▶ Pruning package..."
find "$PACKAGE_DIR" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find "$PACKAGE_DIR" -type d -name "tests" -exec rm -rf {} + 2>/dev/null || true
find "$PACKAGE_DIR" -name "*.pyc" -delete 2>/dev/null || true
find "$PACKAGE_DIR" -name "*.dist-info" -exec rm -rf {} + 2>/dev/null || true

# ── 5. Zip ─────────────────────────────────────────────────
echo "▶ Creating deployment zip..."
cd "$PACKAGE_DIR" && zip -r -q "../$PACKAGE_ZIP" . && cd ..
PACKAGE_SIZE_MB=$(du -sh "$PACKAGE_ZIP" | cut -f1)
echo "  Package size: $PACKAGE_SIZE_MB — $PACKAGE_ZIP"

# ── 6. Deploy to Lambda ────────────────────────────────────
echo "▶ Deploying to Lambda: $FUNCTION_NAME"
aws lambda update-function-code \
    --function-name "$FUNCTION_NAME" \
    --zip-file "fileb://$PACKAGE_ZIP" \
    --output json \
    | python3 -c "import sys,json; d=json.load(sys.stdin); print(f'  ✓ Updated: {d[\"FunctionName\"]} (runtime: {d[\"Runtime\"]})')"

# ── 7. Update environment variables ────────────────────────
if [[ -f .env.lambda ]]; then
    echo "▶ Updating Lambda environment variables from .env.lambda..."
    ENV_JSON=$(python3 -c "
import json
env = {}
with open('.env.lambda') as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            k, v = line.split('=', 1)
            env[k.strip()] = v.strip()
print(json.dumps({'Variables': env}))
")
    aws lambda update-function-configuration \
        --function-name "$FUNCTION_NAME" \
        --environment "$ENV_JSON" \
        --output text > /dev/null
    echo "  ✓ Environment variables updated."
fi

# ── 8. Cleanup ─────────────────────────────────────────────
rm -rf "$PACKAGE_DIR"
echo ""
echo "✅ Deployment complete → $FUNCTION_NAME"
