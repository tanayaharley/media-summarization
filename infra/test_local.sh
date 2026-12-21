#!/bin/bash
# Run the Lambda image under Lambda-like limits (3 GB memory, read-only disk) and invoke it.
# Usage: ./infra/test_local.sh event.json [event2.json ...]
set -euo pipefail
NAME=$(docker run -d --rm --read-only --tmpfs /tmp --memory 3008m -p 9000:8080 media-lambda)
trap 'docker stop -t 1 "$NAME" >/dev/null' EXIT
sleep 4
for event in "$@"; do
  curl -s -m 280 -w '\n%{time_total}s\n' \
    http://localhost:9000/2015-03-31/functions/function/invocations -d @"$event"
done
docker stats --no-stream --format 'memory: {{.MemUsage}}' "$NAME"
