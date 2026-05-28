"""
Extractive Summarizer — NLTK
Scores sentences using a combination of:
  - TF-IDF term weight (how important are the words in this sentence?)
  - Position weight   (sentences near the start/end score higher)
  - Length penalty    (very short or very long sentences are discounted)

Returns the top-k sentences in their original document order,
preserving narrative coherence.
"""

import logging
import math
import re
from collections import Counter
from typing import Optional

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize

# Download required NLTK data on first use
for resource in ("punkt", "punkt_tab", "stopwords"):
    try:
        nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

logger = logging.getLogger(__name__)

STOP_WORDS = set(stopwords.words("english"))
MIN_SENTENCE_WORDS = 5
MAX_SENTENCE_WORDS = 60


class NLTKExtractiveSummarizer:
    """
    Sentence-level extractive summarizer.

    Usage:
        summarizer = NLTKExtractiveSummarizer()
        summary = summarizer.summarize(text, ratio=0.3)
    """

    def summarize(self, text: str, ratio: float = 0.3, n_sentences: Optional[int] = None) -> str:
        """
        Extract the most informative sentences from text.

        Args:
            text:        Input document.
            ratio:       Fraction of sentences to retain (ignored if n_sentences set).
            n_sentences: Exact number of sentences to return.

        Returns:
            Extracted sentences joined into a single string.
        """
        sentences = sent_tokenize(text)
        if len(sentences) <= 2:
            return text  # Nothing to extract from very short input

        # Filter out malformed sentences before scoring
        valid = [s for s in sentences if self._is_valid(s)]
        if not valid:
            return text

        scores = self._score_sentences(valid)

        # Determine how many sentences to keep
        k = n_sentences if n_sentences else max(1, int(len(valid) * ratio))
        k = min(k, len(valid))

        # Select top-k by score, then restore original order
        ranked = sorted(range(len(valid)), key=lambda i: scores[i], reverse=True)
        top_indices = sorted(ranked[:k])

        summary_sentences = [valid[i] for i in top_indices]
        return " ".join(summary_sentences)

    # ------------------------------------------------------------------ #
    # Internal helpers                                                      #
    # ------------------------------------------------------------------ #

    def _is_valid(self, sentence: str) -> bool:
        words = word_tokenize(sentence)
        return MIN_SENTENCE_WORDS <= len(words) <= MAX_SENTENCE_WORDS

    def _score_sentences(self, sentences: list[str]) -> list[float]:
        """Compute composite score for each sentence."""
        word_freq = self._build_word_frequencies(sentences)
        idf = self._build_idf(sentences)
        n = len(sentences)

        scores = []
        for i, sentence in enumerate(sentences):
            tfidf_score = self._tfidf_score(sentence, word_freq, idf)
            position_score = self._position_score(i, n)
            length_score = self._length_score(sentence)

            # Weighted combination: TF-IDF dominates, position as tiebreaker
            composite = (tfidf_score * 0.70) + (position_score * 0.20) + (length_score * 0.10)
            scores.append(composite)

        return scores

    def _build_word_frequencies(self, sentences: list[str]) -> Counter:
        """Term frequency across all sentences, excluding stopwords."""
        words = []
        for s in sentences:
            tokens = word_tokenize(s.lower())
            words.extend([t for t in tokens if t.isalpha() and t not in STOP_WORDS])
        return Counter(words)

    def _build_idf(self, sentences: list[str]) -> dict[str, float]:
        """Inverse document frequency per term (sentence = document)."""
        n = len(sentences)
        doc_freq: Counter = Counter()
        for s in sentences:
            tokens = set(word_tokenize(s.lower()))
            tokens = {t for t in tokens if t.isalpha() and t not in STOP_WORDS}
            doc_freq.update(tokens)
        return {term: math.log(n / (1 + freq)) for term, freq in doc_freq.items()}

    def _tfidf_score(self, sentence: str, word_freq: Counter, idf: dict) -> float:
        tokens = word_tokenize(sentence.lower())
        content_tokens = [t for t in tokens if t.isalpha() and t not in STOP_WORDS]
        if not content_tokens:
            return 0.0
        total_tokens = sum(word_freq.values()) or 1
        score = sum(
            (word_freq[t] / total_tokens) * idf.get(t, 0.0)
            for t in content_tokens
        )
        return score / len(content_tokens)  # normalize by sentence length

    def _position_score(self, index: int, total: int) -> float:
        """
        Position weight: first 10% and last 10% of document get a boost,
        reflecting journalistic and academic writing conventions.
        """
        if total <= 1:
            return 1.0
        relative_pos = index / (total - 1)
        if relative_pos <= 0.10 or relative_pos >= 0.90:
            return 1.0
        elif relative_pos <= 0.25 or relative_pos >= 0.75:
            return 0.75
        return 0.50

    def _length_score(self, sentence: str) -> float:
        """Prefer sentences in the 10–40 word range."""
        wc = len(word_tokenize(sentence))
        if 10 <= wc <= 40:
            return 1.0
        elif wc < 10:
            return wc / 10
        else:
            return max(0.5, 1.0 - (wc - 40) / 80)
