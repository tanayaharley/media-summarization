"""
Media Summarization Pipeline — Main Entry Point
Hybrid extractive-abstractive NLP with dynamic content routing.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from router import ContentRouter
from eval.metrics import SummarizationEvaluator
from utils.preprocessor import TextPreprocessor
from utils.youtube import YouTubeTranscriptFetcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("summarize")


def load_input(input_source: str) -> tuple[str, str]:
    """
    Resolve input to raw text. Returns (raw_text, content_type).
    Supports: local .txt files, YouTube URLs, raw text strings.
    """
    if input_source.startswith("http") and "youtube" in input_source:
        logger.info("Detected YouTube URL — fetching transcript.")
        fetcher = YouTubeTranscriptFetcher()
        text = fetcher.fetch(input_source)
        return text, "video"

    path = Path(input_source)
    # Check the suffix first: exists() raises "File name too long" on pasted article text.
    if path.suffix == ".txt" and len(input_source) < 1024 and path.exists():
        logger.info(f"Loading text file: {path}")
        return path.read_text(encoding="utf-8"), "document"

    # Treat raw string as document text
    return input_source, "document"


def run_pipeline(
    input_source: str,
    mode: str = "hybrid",
    evaluate: bool = False,
    output_path: str | None = None,
) -> dict:
    """
    Execute the full summarization pipeline.

    Args:
        input_source: File path, YouTube URL, or raw text.
        mode:         'extractive' | 'abstractive' | 'hybrid' | 'auto'
        evaluate:     If True, compute ROUGE-L against extractive baseline.
        output_path:  Optional path to write JSON output.

    Returns:
        dict with summary, metadata, and optional eval scores.
    """
    raw_text, detected_type = load_input(input_source)

    preprocessor = TextPreprocessor()
    clean_text = preprocessor.clean(raw_text)

    if not clean_text.strip():
        raise ValueError("Input resolved to empty text after preprocessing.")

    router = ContentRouter()
    strategy = router.route(clean_text, detected_type, override_mode=mode)
    logger.info(f"Routing decision: {strategy['mode']} (reason: {strategy['reason']})")

    summary = strategy["summarizer"].summarize(clean_text)

    original_tokens = len(clean_text.split())
    summary_tokens = len(summary.split())
    compression = round(1 - (summary_tokens / max(original_tokens, 1)), 4)

    result = {
        "summary": summary,
        "method": strategy["mode"],
        "content_type": detected_type,
        "original_length": original_tokens,
        "summary_length": summary_tokens,
        "compression_ratio": compression,
        "routing_reason": strategy["reason"],
    }

    if evaluate:
        evaluator = SummarizationEvaluator()
        scores = evaluator.evaluate(
            hypothesis=summary,
            source=clean_text,
        )
        result["eval_scores"] = scores
        logger.info(f"Evaluation scores: {scores}")

    if output_path:
        Path(output_path).write_text(json.dumps(result, indent=2))
        logger.info(f"Output written to {output_path}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Media Summarization Pipeline — hybrid extractive-abstractive NLP."
    )
    parser.add_argument(
        "--input", required=True,
        help="Text file path, YouTube URL, or quoted raw text.",
    )
    parser.add_argument(
        "--mode", default="auto",
        choices=["extractive", "abstractive", "hybrid", "auto"],
        help="Summarization mode. Default: auto (router decides).",
    )
    parser.add_argument(
        "--evaluate", action="store_true",
        help="Compute ROUGE-L and BERTScore against source.",
    )
    parser.add_argument(
        "--output", default=None,
        help="Optional path to write JSON output.",
    )
    args = parser.parse_args()

    result = run_pipeline(
        input_source=args.input,
        mode=args.mode,
        evaluate=args.evaluate,
        output_path=args.output,
    )

    print("\n" + "=" * 60)
    print(f"  Method       : {result['method']}")
    print(f"  Original     : {result['original_length']} tokens")
    print(f"  Summary      : {result['summary_length']} tokens")
    print(f"  Compression  : {result['compression_ratio'] * 100:.1f}%")
    if "eval_scores" in result:
        scores = result["eval_scores"]
        print(f"  ROUGE-L      : {scores.get('rouge_l', 'N/A')}")
        print(f"  ROUGE-1      : {scores.get('rouge_1', 'N/A')}")
        print(f"  ROUGE-2      : {scores.get('rouge_2', 'N/A')}")
    print("=" * 60)
    print("\nSUMMARY:\n")
    print(result["summary"])


if __name__ == "__main__":
    main()
