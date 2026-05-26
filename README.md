# Media Summarization Pipeline

A production-grade, serverless NLP pipeline that automatically summarizes large volumes of media content — text documents and YouTube videos — using a hybrid extractive-abstractive approach. Built on AWS Lambda and S3, the system scales to 10,000+ items per batch with fault-tolerant processing and dynamic content routing.

> **Published Research:** This pipeline was validated and published as a peer-reviewed paper in the *International Journal of Innovative Research in Technology*, Vol. 10, Issue 8, 2024.

---

## The Problem

Reading through large volumes of media content — news articles, research documents, video transcripts — is time-consuming and doesn't scale. Purely extractive summarizers copy sentences verbatim and miss the big picture. Purely abstractive models hallucinate and lose fidelity to the source. Neither approach alone is production-ready.

This pipeline solves that by combining both: extract the most important sentences first, then rewrite them into a coherent, fluent summary — with dynamic routing that picks the right strategy based on content type and length.

---

## Results

| Metric | Value |
|---|---|
| Content review time reduction | **50%** across 10,000+ media items |
| ROUGE-L improvement over extractive baseline | **38%** |
| Batch scale | **10,000+ items** per run |
| Architecture | Fault-tolerant, parallelized Lambda + SQS |

---

## How It Works

```
Input (text / YouTube URL)
        │
        ▼
  Content Router
  (by type + length)
        │
   ┌────┴────┐
   ▼         ▼
Extractive  Abstractive
(NLTK)      (Transformer)
   └────┬────┘
        ▼
  Hybrid Summary Output
        │
        ▼
  AWS S3 (storage)
  Flask API (serving)
```

1. **Ingestion** — accepts text documents or YouTube URLs; transcripts are extracted automatically for video content
2. **Content Routing** — classifies content by type and length to select the optimal summarization strategy
3. **Extractive Layer** — uses NLTK-based sentence scoring (TF-IDF, position weighting) to identify the most important sentences
4. **Abstractive Layer** — rewrites extracted content into fluent, coherent summaries using transformer models
5. **Output & Storage** — summaries are stored in AWS S3 and served via a Flask REST API

---

## Architecture

- **Compute:** AWS Lambda (parallelized, event-driven)
- **Queue:** AWS SQS for batch job management and fault tolerance
- **Storage:** AWS S3 for input/output persistence
- **API:** Flask REST API for request handling and summary serving
- **NLP:** NLTK (extractive), Transformer models (abstractive)

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.x |
| NLP | NLTK, HuggingFace Transformers |
| Cloud | AWS Lambda, S3, SQS |
| API | Flask |
| Data | Pandas, NumPy |
| Version Control | Git |

---

## Getting Started

### Prerequisites
```bash
pip install -r requirements.txt
```

### Environment Variables
```bash
AWS_ACCESS_KEY_ID=your_key
AWS_SECRET_ACCESS_KEY=your_secret
AWS_REGION=us-east-1
S3_BUCKET_NAME=your_bucket
```

### Run Locally
```bash
# Summarize a text document
python summarize.py --input path/to/document.txt --mode hybrid

# Summarize a YouTube video
python summarize.py --input https://youtube.com/watch?v=... --mode hybrid
```

### Deploy to AWS Lambda
```bash
# Package and deploy
./deploy.sh
```

---

## API Usage

```bash
# POST /summarize
curl -X POST http://localhost:5000/summarize \
  -H "Content-Type: application/json" \
  -d '{"input": "your text or YouTube URL", "mode": "hybrid"}'
```

**Response:**
```json
{
  "summary": "Concise summary of your content...",
  "method": "hybrid",
  "original_length": 1240,
  "summary_length": 187,
  "compression_ratio": 0.85
}
```

---

## Project Structure

```
media-summarization-pipeline/
├── summarize.py           # Main entry point
├── router.py              # Content type + length routing logic
├── extractive/
│   └── nltk_summarizer.py # NLTK-based extractive summarization
├── abstractive/
│   └── transformer.py     # Transformer-based abstractive summarization
├── api/
│   └── app.py             # Flask REST API
├── aws/
│   ├── lambda_handler.py  # AWS Lambda entry point
│   └── sqs_worker.py      # SQS batch processing
├── utils/
│   ├── youtube.py         # YouTube transcript extraction
│   └── preprocessor.py    # Text cleaning and normalization
├── requirements.txt
└── deploy.sh
```

---

## Publication

> Harley, T; Bari, R; Rajput, A; Kandalkar, S. et al. *Media Summarization — Maximizing Efficiency and Productivity.*
> International Journal of Innovative Research in Technology, Vol. 10, Issue 8, 2024.

---

## Author

**Tanaya Harley**
**Rudresh Bari**
**Aditya Rajput**
**Sanat Kandalkar**
