"""
Content Router
Classifies input by content type and token length, then selects the
optimal summarization strategy: extractive, abstractive, or hybrid.

Routing logic
─────────────
Length buckets (word count):
  short   : < 200 words   → extractive  (low info density, abstraction adds noise)
  medium  : 200–800 words → hybrid      (balanced; extract key sentences, then rewrite)
  long    : > 800 words   → hybrid      (default for long-form)

Content type overrides:
  video   : always hybrid  (transcripts are conversational; abstraction improves fluency)
  document: follow length routing

Mode override:
  If caller passes an explicit mode (not 'auto'), that always wins.
"""

import logging
from dataclasses import dataclass
from typing import Literal

from extractive.nltk_summarizer import NLTKExtractiveSummarizer
from abstractive.transformer import TransformerAbstractiveSummarizer

logger = logging.getLogger(__name__)

ContentType = Literal["document", "video"]
SummarizationMode = Literal["extractive", "abstractive", "hybrid", "auto"]

# Word-count thresholds that drive routing decisions
SHORT_THRESHOLD = 200
LONG_THRESHOLD = 800


@dataclass
class RoutingDecision:
    mode: str
    summarizer: object
    reason: str


class HybridSummarizer:
    """
    Combines extractive (NLTK) and abstractive (Transformer) layers.
    Step 1: Extract top sentences to reduce input length for the transformer.
    Step 2: Pass extracted content through the abstractive model for fluency.
    """

    def __init__(self):
        self._extractive = NLTKExtractiveSummarizer()
        self._abstractive = TransformerAbstractiveSummarizer()

    def summarize(self, text: str) -> str:
        extracted = self._extractive.summarize(text, ratio=0.4)
        if not extracted.strip():
            extracted = text
        return self._abstractive.summarize(extracted)


class ContentRouter:
    """
    Routes an input document to the appropriate summarization strategy.
    """

    def __init__(self):
        self._extractive = NLTKExtractiveSummarizer()
        self._abstractive = TransformerAbstractiveSummarizer()
        self._hybrid = HybridSummarizer()

    def _word_count(self, text: str) -> int:
        return len(text.split())

    def _classify_length(self, word_count: int) -> str:
        if word_count < SHORT_THRESHOLD:
            return "short"
        elif word_count <= LONG_THRESHOLD:
            return "medium"
        return "long"

    def route(
        self,
        text: str,
        content_type: ContentType = "document",
        override_mode: SummarizationMode = "auto",
    ) -> dict:
        """
        Determine and return the routing decision.

        Returns:
            dict with keys: mode (str), summarizer (callable), reason (str)
        """
        wc = self._word_count(text)
        length_bucket = self._classify_length(wc)

        # --- Explicit override ---
        if override_mode and override_mode != "auto":
            summarizer = self._resolve_summarizer(override_mode)
            reason = f"Explicit override: {override_mode} (wc={wc})"
            logger.debug(reason)
            return {"mode": override_mode, "summarizer": summarizer, "reason": reason}

        # --- Content-type override: video always hybrid ---
        if content_type == "video":
            reason = f"Video transcript detected → hybrid for fluency (wc={wc})"
            logger.debug(reason)
            return {"mode": "hybrid", "summarizer": self._hybrid, "reason": reason}

        # --- Length-based routing ---
        if length_bucket == "short":
            reason = (
                f"Short document ({wc} words < {SHORT_THRESHOLD}) "
                "→ extractive preserves all key content"
            )
            return {"mode": "extractive", "summarizer": self._extractive, "reason": reason}

        elif length_bucket == "medium":
            reason = (
                f"Medium document ({wc} words, {SHORT_THRESHOLD}–{LONG_THRESHOLD}) "
                "→ hybrid balances fidelity and fluency"
            )
            return {"mode": "hybrid", "summarizer": self._hybrid, "reason": reason}

        else:  # long
            reason = (
                f"Long document ({wc} words > {LONG_THRESHOLD}) "
                "→ hybrid: extract first to fit transformer context window"
            )
            return {"mode": "hybrid", "summarizer": self._hybrid, "reason": reason}

    def _resolve_summarizer(self, mode: str):
        mapping = {
            "extractive": self._extractive,
            "abstractive": self._abstractive,
            "hybrid": self._hybrid,
        }
        if mode not in mapping:
            raise ValueError(f"Unknown summarization mode: '{mode}'")
        return mapping[mode]
