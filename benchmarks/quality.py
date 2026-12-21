"""ROUGE against human-written references:  python -m benchmarks.quality --articles 60

Scoring against human highlights matters. `eval/metrics.py` falls back to the extractive
summary as its reference, and against that reference the extractive baseline always
scores 1.0, so no improvement over it can be shown.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from abstractive.transformer import TransformerAbstractiveSummarizer
from benchmarks.data_loader import load_articles
from eval.metrics import SummarizationEvaluator
from extractive.nltk_summarizer import NLTKExtractiveSummarizer
from router import HybridSummarizer
from utils.preprocessor import TextPreprocessor

RESULTS = Path(__file__).parent / "results"


def main(n):
    articles = load_articles(n)
    extractive, clean = NLTKExtractiveSummarizer(), TextPreprocessor().clean
    systems = {
        "extractive_30pct": lambda t: extractive.summarize(t, ratio=0.3),
        "extractive_3_sentences": lambda t: extractive.summarize(t, n_sentences=3),
        "hybrid": HybridSummarizer().summarize,
        "abstractive": TransformerAbstractiveSummarizer().summarize}
    texts, evaluator, report = [clean(a) for a in articles["article"]], SummarizationEvaluator(), {}
    for name, summarize in systems.items():
        start = time.time()
        outputs = [summarize(t) for t in texts]
        scores = [evaluator.evaluate(o, t, reference=r)
                  for o, t, r in zip(outputs, texts, articles["highlights"])]
        report[name] = {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}
        report[name]["mean_words"] = float(np.mean([len(o.split()) for o in outputs]))
        report[name]["word_reduction"] = float(np.mean(
            [1 - len(o.split()) / len(t.split()) for o, t in zip(outputs, texts)]))
        report[name]["seconds_per_item"] = (time.time() - start) / n
    for name in ("hybrid", "abstractive"):
        for base in ("extractive_30pct", "extractive_3_sentences"):
            report[name][f"rouge_l_gain_vs_{base}"] = report[name]["rouge_l"] / report[base]["rouge_l"] - 1
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "quality.json").write_text(json.dumps({"articles": n, "systems": report}, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--articles", type=int, default=60)
    main(parser.parse_args().articles)
