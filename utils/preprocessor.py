"""
Text Preprocessor
Cleans and normalizes raw text before summarization.

Handles:
  - HTML/XML tag stripping
  - Boilerplate removal (timestamps, speaker labels, filler phrases)
  - Whitespace normalization
  - Unicode normalization
  - Duplicate sentence deduplication
"""

import re
import unicodedata

import nltk
from nltk.tokenize import sent_tokenize

for _resource in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{_resource}")
    except LookupError:
        nltk.download(_resource, quiet=True)


class TextPreprocessor:
    """
    Pre-summarization text cleaning pipeline.

    Usage:
        preprocessor = TextPreprocessor()
        clean_text = preprocessor.clean(raw_text)
    """

    # Patterns compiled once at class level for efficiency
    _HTML_TAG = re.compile(r"<[^>]+>")
    _URL = re.compile(r"https?://\S+|www\.\S+")
    _TIMESTAMPS = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
    _SPEAKER_LABEL = re.compile(r"^[A-Z][A-Z\s]{1,20}:\s*", re.MULTILINE)
    _WHITESPACE = re.compile(r"\s+")
    _REPEATED_PUNCT = re.compile(r"([.!?])\1+")
    _AD_PATTERNS = re.compile(
        r"\[.*?(?:subscribe|like|click|sponsor|ad)\]",
        re.IGNORECASE,
    )

    def clean(self, text: str, deduplicate: bool = True) -> str:
        """
        Apply the full cleaning pipeline to raw text.

        Args:
            text:         Raw input text.
            deduplicate:  If True, remove near-duplicate sentences.

        Returns:
            Cleaned text string.
        """
        text = self._normalize_unicode(text)
        text = self._strip_html(text)
        text = self._remove_urls(text)
        text = self._remove_boilerplate(text)
        text = self._normalize_whitespace(text)

        if deduplicate:
            text = self._deduplicate_sentences(text)

        return text.strip()

    # ------------------------------------------------------------------ #
    # Pipeline steps                                                        #
    # ------------------------------------------------------------------ #

    def _normalize_unicode(self, text: str) -> str:
        """Normalize to NFC and replace curly quotes with straight ASCII."""
        text = unicodedata.normalize("NFC", text)
        replacements = {
            "\u2018": "'", "\u2019": "'",
            "\u201c": '"', "\u201d": '"',
            "\u2013": "-", "\u2014": "-",
            "\u2026": "...",
        }
        for char, replacement in replacements.items():
            text = text.replace(char, replacement)
        return text

    def _strip_html(self, text: str) -> str:
        return self._HTML_TAG.sub(" ", text)

    def _remove_urls(self, text: str) -> str:
        return self._URL.sub("", text)

    def _remove_boilerplate(self, text: str) -> str:
        text = self._TIMESTAMPS.sub("", text)
        text = self._SPEAKER_LABEL.sub("", text)
        text = self._AD_PATTERNS.sub("", text)
        text = self._REPEATED_PUNCT.sub(r"\1", text)
        return text

    def _normalize_whitespace(self, text: str) -> str:
        return self._WHITESPACE.sub(" ", text)

    def _deduplicate_sentences(self, text: str) -> str:
        """
        Remove near-duplicate sentences using exact string matching
        on lowercased, stripped content. Preserves first occurrence.
        """
        sentences = sent_tokenize(text)
        seen: set[str] = set()
        unique = []
        for sentence in sentences:
            key = sentence.lower().strip()
            if key not in seen:
                seen.add(key)
                unique.append(sentence)
        return " ".join(unique)
