"""
Abstractive Summarizer — HuggingFace Transformers (BART)
Model: facebook/bart-large-cnn  (fine-tuned on CNN/DailyMail news)

Handles long documents by splitting into overlapping chunks that fit
within BART's 1024-token context window, summarizing each chunk, then
concatenating and doing a final summarization pass over the merged output.

This two-pass approach is what enables production-grade processing of
long-form content without truncation artifacts.
"""

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

# Lazy-load the model so Lambda cold starts aren't blocked by imports
_pipeline = None

MODEL_NAME = os.getenv("SUMMARIZATION_MODEL", "facebook/bart-large-cnn")

# BART tokenizer limit (in tokens). We use a conservative word-based
# proxy (~0.75 tokens/word) to avoid tokenizer calls at routing time.
MAX_CHUNK_WORDS = 700
CHUNK_OVERLAP_WORDS = 50


def _get_pipeline():
    """Lazy-initialize the HuggingFace summarization pipeline."""
    global _pipeline
    if _pipeline is None:
        try:
            from transformers import pipeline as hf_pipeline
            logger.info(f"Loading summarization model: {MODEL_NAME}")
            _pipeline = hf_pipeline(
                "summarization",
                model=MODEL_NAME,
                tokenizer=MODEL_NAME,
                # Use GPU if available, otherwise CPU
                device=_get_device(),
            )
            logger.info("Model loaded successfully.")
        except Exception as exc:
            logger.error(f"Failed to load model {MODEL_NAME}: {exc}")
            raise
    return _pipeline


def _get_device() -> int:
    """Return GPU device index if CUDA is available, else -1 (CPU)."""
    try:
        import torch
        return 0 if torch.cuda.is_available() else -1
    except ImportError:
        return -1


class TransformerAbstractiveSummarizer:
    """
    Abstractive summarizer backed by BART-large-CNN.

    For inputs longer than MAX_CHUNK_WORDS, applies a two-pass strategy:
      Pass 1: Summarize overlapping chunks independently.
      Pass 2: Summarize the concatenated chunk summaries.

    Usage:
        summarizer = TransformerAbstractiveSummarizer()
        summary = summarizer.summarize(text)
    """

    def summarize(self, text: str, max_output_tokens: int = 256) -> str:
        """
        Summarize input text abstractively.

        Args:
            text:             Input text (pre-extracted or raw).
            max_output_tokens: Max tokens in the final summary.

        Returns:
            Fluent abstractive summary string.
        """
        words = text.split()
        if len(words) <= MAX_CHUNK_WORDS:
            return self._summarize_chunk(text, max_length=max_output_tokens)

        logger.info(
            f"Input length {len(words)} words exceeds chunk limit "
            f"({MAX_CHUNK_WORDS}). Applying two-pass chunked summarization."
        )
        chunks = self._split_into_chunks(words)
        logger.info(f"Split into {len(chunks)} chunks.")

        chunk_summaries = [
            self._summarize_chunk(chunk, max_length=150)
            for chunk in chunks
        ]

        merged = " ".join(chunk_summaries)
        logger.info("Running final consolidation pass over chunk summaries.")
        return self._summarize_chunk(merged, max_length=max_output_tokens)

    # ------------------------------------------------------------------ #
    # Internal helpers                                                      #
    # ------------------------------------------------------------------ #

    def _summarize_chunk(self, text: str, max_length: int = 256) -> str:
        pipe = _get_pipeline()
        # min_length: avoid degenerate one-word summaries
        min_length = min(30, max(10, max_length // 4))
        try:
            result = pipe(
                text,
                max_length=max_length,
                min_length=min_length,
                do_sample=False,      # greedy / beam search for reproducibility
                num_beams=4,
                length_penalty=2.0,   # favour longer, more informative outputs
                early_stopping=True,
                truncation=True,
            )
            return result[0]["summary_text"].strip()
        except Exception as exc:
            logger.warning(f"Abstractive summarization failed for chunk: {exc}")
            # Graceful fallback: return first 3 sentences of input
            from nltk.tokenize import sent_tokenize
            sentences = sent_tokenize(text)
            return " ".join(sentences[:3])

    def _split_into_chunks(self, words: list[str]) -> list[str]:
        """
        Split word list into overlapping chunks of MAX_CHUNK_WORDS each,
        with CHUNK_OVERLAP_WORDS overlap to preserve cross-boundary context.
        """
        chunks = []
        step = MAX_CHUNK_WORDS - CHUNK_OVERLAP_WORDS
        start = 0
        while start < len(words):
            end = start + MAX_CHUNK_WORDS
            chunk_words = words[start:end]
            chunks.append(" ".join(chunk_words))
            if end >= len(words):
                break
            start += step
        return chunks
