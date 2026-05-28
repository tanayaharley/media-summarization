"""
Flask REST API — Media Summarization Pipeline
Exposes a single POST /summarize endpoint.

Response schema (matches README exactly):
{
    "summary":          str,
    "method":           str,   # extractive | abstractive | hybrid
    "content_type":     str,   # document | video
    "original_length":  int,   # word count
    "summary_length":   int,   # word count
    "compression_ratio": float,
    "routing_reason":   str,
    "eval_scores":      dict   # optional; only if ?evaluate=true
}
"""

import logging
import os
import sys
import time

from flask import Flask, jsonify, request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from summarize import run_pipeline

logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False


# ------------------------------------------------------------------ #
# Health check                                                         #
# ------------------------------------------------------------------ #

@app.route("/health", methods=["GET"])
def health():
    """Liveness probe — returns 200 if the service is up."""
    return jsonify({"status": "ok", "service": "media-summarization-api"}), 200


# ------------------------------------------------------------------ #
# Main summarization endpoint                                          #
# ------------------------------------------------------------------ #

@app.route("/summarize", methods=["POST"])
def summarize():
    """
    Summarize a text document or YouTube video.

    Request body (JSON):
        input    (str, required) : Raw text or YouTube URL.
        mode     (str, optional) : 'extractive' | 'abstractive' | 'hybrid' | 'auto'
        evaluate (bool, optional): If true, include ROUGE scores in response.

    Returns:
        JSON response with summary and metadata.
    """
    start = time.perf_counter()

    body = request.get_json(silent=True)
    if not body:
        return _error("Request body must be valid JSON.", 400)

    input_text = body.get("input", "").strip()
    if not input_text:
        return _error("Field 'input' is required and must not be empty.", 400)

    mode = body.get("mode", "auto")
    valid_modes = {"extractive", "abstractive", "hybrid", "auto"}
    if mode not in valid_modes:
        return _error(f"Invalid mode '{mode}'. Choose from: {sorted(valid_modes)}.", 400)

    evaluate = bool(body.get("evaluate", False))

    try:
        result = run_pipeline(
            input_source=input_text,
            mode=mode,
            evaluate=evaluate,
        )
    except ValueError as exc:
        logger.warning(f"Validation error: {exc}")
        return _error(str(exc), 422)
    except Exception as exc:
        logger.exception(f"Pipeline error: {exc}")
        return _error("Summarization failed. Check server logs.", 500)

    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
    result["processing_time_ms"] = elapsed_ms

    return jsonify(result), 200


# ------------------------------------------------------------------ #
# Batch endpoint                                                       #
# ------------------------------------------------------------------ #

@app.route("/summarize/batch", methods=["POST"])
def summarize_batch():
    """
    Summarize a batch of inputs.

    Request body (JSON):
        items (list[{input, mode?}], required): List of items to summarize.
        evaluate (bool, optional): Apply evaluation to all items.

    Returns:
        JSON list of summarization results in input order.
        Failed items include an 'error' field instead of 'summary'.
    """
    body = request.get_json(silent=True)
    if not body:
        return _error("Request body must be valid JSON.", 400)

    items = body.get("items", [])
    if not isinstance(items, list) or not items:
        return _error("Field 'items' must be a non-empty list.", 400)

    MAX_BATCH = int(os.getenv("MAX_BATCH_SIZE", 50))
    if len(items) > MAX_BATCH:
        return _error(f"Batch size {len(items)} exceeds maximum of {MAX_BATCH}.", 413)

    evaluate = bool(body.get("evaluate", False))
    results = []

    for i, item in enumerate(items):
        input_text = item.get("input", "").strip()
        if not input_text:
            results.append({"index": i, "error": "Empty or missing 'input'."})
            continue

        mode = item.get("mode", "auto")
        try:
            result = run_pipeline(
                input_source=input_text,
                mode=mode,
                evaluate=evaluate,
            )
            result["index"] = i
            results.append(result)
        except Exception as exc:
            logger.warning(f"Batch item {i} failed: {exc}")
            results.append({"index": i, "error": str(exc)})

    return jsonify({"results": results, "total": len(results)}), 200


# ------------------------------------------------------------------ #
# Error handling                                                       #
# ------------------------------------------------------------------ #

@app.errorhandler(404)
def not_found(_):
    return _error("Endpoint not found.", 404)


@app.errorhandler(405)
def method_not_allowed(_):
    return _error("Method not allowed.", 405)


def _error(message: str, status: int):
    return jsonify({"error": message}), status


# ------------------------------------------------------------------ #
# Entry point                                                          #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    debug = os.getenv("FLASK_ENV", "production") == "development"
    logger.info(f"Starting Media Summarization API on port {port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
