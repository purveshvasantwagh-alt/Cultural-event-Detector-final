"""How much the retriever trusts its best match. No model needed, so it is easy to test.

CLIP image-to-text cosine similarities are small numbers (0.27 to 0.37 for the best
match on the 50 benchmark images), so the thresholds must be on that scale.

These two values were set by hand after looking at the score range on the benchmark.
They have NOT been validated on separate images.
"""

MIN_SIMILARITY = 0.22  # below this, nothing in the knowledge base looks related
CONFIDENT_GAP = 0.02   # lead of the 1st entry over the 2nd needed to show only the 1st


def retrieval_confidence(results):
    """Return 'high', 'low' or 'none' for results sorted by similarity."""
    if not results:
        return "none"
    top = float(results[0]["similarity_score"])
    if top < MIN_SIMILARITY:
        return "none"
    second = float(results[1]["similarity_score"]) if len(results) > 1 else 0.0
    return "high" if top - second >= CONFIDENT_GAP else "low"


def entries_for_prompt(results):
    """high: the best entry only. low: the three best, the model chooses. none: nothing."""
    level = retrieval_confidence(results)
    return results[: {"high": 1, "low": 3, "none": 0}[level]]
