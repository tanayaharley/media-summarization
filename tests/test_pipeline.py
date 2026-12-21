"""
Unit Tests — Media Summarization Pipeline
Run with: pytest tests/ -v --cov=. --cov-report=term-missing
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from unittest.mock import patch, MagicMock


# ------------------------------------------------------------------ #
# Fixtures                                                             #
# ------------------------------------------------------------------ #

SHORT_TEXT = "Breaking news: A major earthquake struck the region. Emergency services are responding."

MEDIUM_TEXT = """
Artificial intelligence has transformed the way we process and understand large volumes of text.
Modern natural language processing systems can now summarize lengthy documents in seconds,
extracting key information while preserving the original meaning and context.
This technology has broad applications in journalism, healthcare, and business intelligence.
News organizations use automated summarization to provide quick digests of breaking stories.
Medical professionals benefit from AI-generated summaries of patient records and research papers.
The hybrid approach — combining extractive and abstractive methods — has proven most effective
for production environments where both speed and accuracy are critical requirements.
Researchers continue to improve these models, pushing ROUGE scores higher with each iteration.
The challenge of hallucination remains an active research area across the field.
""".strip()

assert len(MEDIUM_TEXT.split()) < 200
MEDIUM_DOC = (MEDIUM_TEXT + " ") * 2   # 200-800 words
LONG_TEXT = (MEDIUM_TEXT + " ") * 8    # > 800 words


# ------------------------------------------------------------------ #
# TextPreprocessor tests                                               #
# ------------------------------------------------------------------ #

class TestTextPreprocessor:
    def setup_method(self):
        from utils.preprocessor import TextPreprocessor
        self.preprocessor = TextPreprocessor()

    def test_strips_html_tags(self):
        raw = "<p>Hello <b>world</b></p>"
        result = self.preprocessor.clean(raw)
        assert "<" not in result
        assert "Hello" in result
        assert "world" in result

    def test_removes_urls(self):
        raw = "Visit https://example.com for more information."
        result = self.preprocessor.clean(raw)
        assert "https://" not in result
        assert "for more information" in result

    def test_normalizes_whitespace(self):
        raw = "This   has   extra    spaces\n\nand newlines."
        result = self.preprocessor.clean(raw)
        assert "  " not in result

    def test_empty_input(self):
        result = self.preprocessor.clean("")
        assert result == ""

    def test_deduplication_removes_repeated_sentences(self):
        text = "The cat sat on the mat. The cat sat on the mat. The dog barked."
        result = self.preprocessor.clean(text, deduplicate=True)
        # Should appear only once
        assert result.count("The cat sat on the mat") == 1


# ------------------------------------------------------------------ #
# ContentRouter tests                                                  #
# ------------------------------------------------------------------ #

class TestContentRouter:
    def setup_method(self):
        # Patch the actual summarizers to avoid loading models in tests
        with patch("router.NLTKExtractiveSummarizer"), \
             patch("router.TransformerAbstractiveSummarizer"):
            from router import ContentRouter
            self.router = ContentRouter()

    def test_short_document_routes_extractive(self):
        decision = self.router.route(SHORT_TEXT, content_type="document")
        assert decision["mode"] == "extractive"

    def test_medium_document_routes_hybrid(self):
        decision = self.router.route(MEDIUM_DOC, content_type="document")
        assert decision["mode"] == "hybrid"

    def test_long_document_routes_hybrid(self):
        decision = self.router.route(LONG_TEXT, content_type="document")
        assert decision["mode"] == "hybrid"

    def test_video_always_routes_hybrid(self):
        decision = self.router.route(SHORT_TEXT, content_type="video")
        assert decision["mode"] == "hybrid"

    def test_explicit_override_respected(self):
        decision = self.router.route(MEDIUM_TEXT, override_mode="extractive")
        assert decision["mode"] == "extractive"

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            self.router.route(MEDIUM_TEXT, override_mode="magic")

    def test_routing_decision_has_required_keys(self):
        decision = self.router.route(MEDIUM_TEXT, content_type="document")
        assert "mode" in decision
        assert "summarizer" in decision
        assert "reason" in decision


# ------------------------------------------------------------------ #
# NLTKExtractiveSummarizer tests                                       #
# ------------------------------------------------------------------ #

class TestNLTKExtractiveSummarizer:
    def setup_method(self):
        from extractive.nltk_summarizer import NLTKExtractiveSummarizer
        self.summarizer = NLTKExtractiveSummarizer()

    def test_output_is_shorter_than_input(self):
        summary = self.summarizer.summarize(MEDIUM_TEXT, ratio=0.3)
        assert len(summary.split()) < len(MEDIUM_TEXT.split())

    def test_very_short_input_returned_as_is(self):
        text = "Hello world."
        summary = self.summarizer.summarize(text)
        assert summary == text

    def test_n_sentences_respected(self):
        from nltk.tokenize import sent_tokenize
        summary = self.summarizer.summarize(MEDIUM_TEXT, n_sentences=2)
        sentences = sent_tokenize(summary)
        assert len(sentences) <= 3  # Allow for minor tokenization edge cases

    def test_output_is_non_empty(self):
        summary = self.summarizer.summarize(MEDIUM_TEXT)
        assert len(summary.strip()) > 0

    def test_ratio_extremes(self):
        # ratio=1.0 should return (nearly) all sentences
        full = self.summarizer.summarize(MEDIUM_TEXT, ratio=1.0)
        # ratio=0.1 should be very short
        short = self.summarizer.summarize(MEDIUM_TEXT, ratio=0.1)
        assert len(full.split()) > len(short.split())


# ------------------------------------------------------------------ #
# SummarizationEvaluator tests                                         #
# ------------------------------------------------------------------ #

class TestSummarizationEvaluator:
    def setup_method(self):
        from eval.metrics import SummarizationEvaluator
        self.evaluator = SummarizationEvaluator()

    def test_evaluate_returns_rouge_scores(self):
        scores = self.evaluator.evaluate(
            hypothesis="AI transforms text processing and understanding.",
            source=MEDIUM_TEXT,
            reference="Artificial intelligence transforms text processing and understanding.",
        )
        assert "rouge_l" in scores
        assert 0.0 <= scores["rouge_l"] <= 1.0

    def test_identical_hypothesis_and_reference_score_high(self):
        text = "AI transforms text processing."
        scores = self.evaluator.evaluate(
            hypothesis=text,
            source=MEDIUM_TEXT,
            reference=text,
        )
        assert scores["rouge_l"] >= 0.95

    def test_evaluate_builds_reference_when_not_provided(self):
        """Should not raise even without an explicit reference."""
        scores = self.evaluator.evaluate(
            hypothesis="AI is useful.",
            source=MEDIUM_TEXT,
        )
        assert "rouge_l" in scores

    def test_evaluate_batch(self):
        pairs = [
            {"hypothesis": "AI is useful.", "source": MEDIUM_TEXT},
            {"hypothesis": "NLP processes text.", "source": MEDIUM_TEXT},
        ]
        results = self.evaluator.evaluate_batch(pairs)
        assert len(results) == 2
        for r in results:
            assert "rouge_l" in r


# ------------------------------------------------------------------ #
# Flask API tests                                                      #
# ------------------------------------------------------------------ #

class TestFlaskAPI:
    def setup_method(self):
        with patch("summarize.run_pipeline") as mock_pipeline:
            mock_pipeline.return_value = {
                "summary": "Test summary.",
                "method": "hybrid",
                "content_type": "document",
                "original_length": 100,
                "summary_length": 20,
                "compression_ratio": 0.80,
                "routing_reason": "test",
            }
            from api.app import app
            app.config["TESTING"] = True
            self.client = app.test_client()

    def test_health_endpoint_returns_200(self):
        response = self.client.get("/health")
        assert response.status_code == 200
        data = response.get_json()
        assert data["status"] == "ok"

    def test_missing_input_returns_400(self):
        response = self.client.post(
            "/summarize",
            json={},
            content_type="application/json",
        )
        assert response.status_code == 400

    def test_invalid_mode_returns_400(self):
        response = self.client.post(
            "/summarize",
            json={"input": SHORT_TEXT, "mode": "telepathy"},
            content_type="application/json",
        )
        assert response.status_code == 400

    def test_invalid_json_returns_400(self):
        response = self.client.post(
            "/summarize",
            data="not json",
            content_type="text/plain",
        )
        assert response.status_code == 400

    def test_404_on_unknown_route(self):
        response = self.client.get("/nonexistent")
        assert response.status_code == 404
