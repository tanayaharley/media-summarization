# Media Summarization Pipeline

Summarizes articles and YouTube transcripts with a hybrid approach: NLTK picks the key sentences, then BART rewrites
them. A router chooses the strategy by content type and length. Served through Flask, AWS Lambda, or an SQS batch worker.

```
text / YouTube URL -> clean -> router -> extractive (NLTK) | hybrid (NLTK + BART) -> API response or S3
```

## Results

**Quality:** 60 CNN/DailyMail test articles scored against human-written highlights.

| Method | ROUGE-L | ROUGE-1 | Words |
|---|---|---|---|
| Extractive, 30% of sentences | 0.206 | 0.304 | 178 |
| Extractive, 3 sentences | 0.252 | 0.377 | 68 |
| **Hybrid** | **0.317** | **0.425** | 47 |
| BART on the full article | 0.321 | 0.439 | 51 |

The hybrid beats the 3-sentence extractive summary by 26% on ROUGE-L, and the longer 30% version by 54% (part of that
gap is length). It performs about the same as BART alone at similar speed.

**Batch processing:** 10,000 items ran through the SQS worker in 7.6 minutes (about 22 per second). All 9,980 valid items were written to S3, and the 20 deliberately malformed ones failed without affecting the rest. This used simulated AWS (moto) on one laptop in extractive mode. The Lambda
deployment has not been load-tested on real AWS.

## Run it

```bash
pip install -r requirements.txt
python -m pytest
python summarize.py --input article.txt --mode auto
python -m api.app
python -m benchmarks.quality --articles 60
python -m benchmarks.throughput --items 10000
```

```bash
curl -X POST http://localhost:5000/summarize -H "Content-Type: application/json" \
  -d '{"input": "your text or YouTube URL", "mode": "hybrid"}'
```

## Deploy

`infra/deploy.sh` builds the container image, pushes it to ECR, and creates the queue, dead-letter queue, Lambda function,
and results bucket. Then test it with a small batch, and remove it when done:

```bash
./infra/deploy.sh
python -m benchmarks.aws_batch --items 20 --mode hybrid
./infra/teardown.sh
```

Concurrency is capped at 5 to limit cost. BART and PyTorch exceed Lambda's 250 MB zip limit, so `deploy.sh` in the root
only suits an extractive-only build.

## Project history

| When | What |
|---|---|
| Apr 2024 | Original pipeline co-developed with [rudresh2508](https://github.com/rudresh2508) and published as *Media Summarization: Maximizing Efficiency and Productivity*, International Journal of Innovative Research in Technology (IJIRT), Vol. 10, Issue 8, 2024. Original code: [rudresh2508/Media_summarization](https://github.com/rudresh2508/Media_summarization). |
| May 2026 | Rebuilt as a production-style pipeline: hybrid extractive-abstractive routing, ROUGE-L evaluation, SQS batch worker. |
| Dec 2026 | Fixed long-text handling, added benchmarks against an extractive baseline, AWS-simulated (moto) batch tests and a tested Lambda container image. |

The April 2024 commits are linked into this repository's history with their original authors and dates.
