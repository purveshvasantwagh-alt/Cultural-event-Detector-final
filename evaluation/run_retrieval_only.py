"""Retrieval-only evaluation: NO LLaVA, runs on a normal laptop (CLIP on CPU is enough).

Put this file in  evaluation/  of your project and run from the project folder:
    python evaluation/run_retrieval_only.py

What it measures (against the labels in evaluation/benchmark.json):
  * top-1 / top-3 retrieval accuracy of the real pipeline (CLIP search + your reranker)
  * top-1 accuracy with similarity only (no reranker), to see what the reranker adds
  * the top-1 similarity and the gap to the 2nd result for every image, and how many
    images fall into the high / medium / low confidence buckets used in main.py
  * benchmark labels that match no knowledge-base title (those can never be retrieved)

Output: evaluation/results/retrieval_only_results.csv and retrieval_only_summary.json
"""
import csv
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retrieval.retriever import CulturalRetriever  # noqa: E402

try:  # use the same thresholds as the real pipeline
    from main import (HIGH_CONFIDENCE_GAP, HIGH_CONFIDENCE_SIMILARITY,
                      MEDIUM_CONFIDENCE_GAP, MEDIUM_CONFIDENCE_SIMILARITY)
except Exception:  # importing main needs the LLaVA libraries; fall back to the values in main.py
    HIGH_CONFIDENCE_SIMILARITY, MEDIUM_CONFIDENCE_SIMILARITY = 0.78, 0.66
    HIGH_CONFIDENCE_GAP, MEDIUM_CONFIDENCE_GAP = 0.08, 0.04

BENCHMARK = PROJECT_ROOT / "evaluation" / "benchmark.json"
TEST_IMAGE_DIR = PROJECT_ROOT / "data" / "test_images"
OUTPUT = PROJECT_ROOT / "evaluation" / "results"
DEFAULT_QUESTION = "What cultural tradition, ritual, or symbolism is shown in this image?"


def tokens(text):
    text = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]+", " ", text).split()


def names_match(a, b):
    """Equal after normalising, or one name's words are all inside the other (2+ words)."""
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return False
    if ta == tb:
        return True
    if len(ta) >= 2 and set(ta) <= set(tb):
        return True
    return len(tb) >= 2 and set(tb) <= set(ta)


def is_correct(title, names):
    return any(names_match(n, title) for n in names)


def confidence_bucket(top_sim, gap):
    if top_sim >= HIGH_CONFIDENCE_SIMILARITY and gap >= HIGH_CONFIDENCE_GAP:
        return "high"
    if top_sim >= MEDIUM_CONFIDENCE_SIMILARITY or gap >= MEDIUM_CONFIDENCE_GAP:
        return "medium"
    return "low"


def load_samples():
    payload = json.loads(BENCHMARK.read_text(encoding="utf-8-sig"))
    samples = payload["samples"]
    for s in samples:
        if s.get("annotation_status") != "verified":
            sys.exit(f"Label not verified: {s.get('image')}. Check the image, then set annotation_status to verified.")
        if not (TEST_IMAGE_DIR / s["image"]).is_file():
            sys.exit(f"Image not found: {TEST_IMAGE_DIR / s['image']}")
    return samples


def main():
    samples = load_samples()
    print(f"Loaded {len(samples)} verified benchmark images. Loading CLIP and the knowledge base...")
    retriever = CulturalRetriever()
    kb_titles = {str(m.get("title", "")) for m in getattr(retriever, "metadata", []) if isinstance(m, dict)}

    no_kb_match = [s["image"] for s in samples
                   if not any(is_correct(t, [s["expected_entity"]] + s.get("expected_aliases", [])) for t in kb_titles)]
    if no_kb_match:
        print("\nWARNING: these labels match NO knowledge-base title (fix the label or add a KB entry):")
        for name in no_kb_match:
            print("  ", name)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, s in enumerate(samples, 1):
        names = [s["expected_entity"]] + s.get("expected_aliases", [])
        question = s.get("question") or DEFAULT_QUESTION
        # top_k=1000 returns every candidate, already reranked: [0] is what the pipeline would pick
        items = retriever.retrieve(question=question, image_path=str(TEST_IMAGE_DIR / s["image"]), top_k=1000)
        row = {"image": s["image"], "expected_entity": s["expected_entity"]}
        if not items:
            row.update(error="no results")
            rows.append(row)
            continue
        sims = [float(x.get("similarity_score", 0.0) or 0.0) for x in items]
        by_sim = max(items, key=lambda x: float(x.get("similarity_score", 0.0) or 0.0))
        top1 = items[0]
        sim1 = sims[0]
        gap = sim1 - (sims[1] if len(sims) > 1 else 0.0)
        row.update(
            top1_title=top1.get("title"), top1_similarity=round(sim1, 4),
            top1_rerank=top1.get("rerank_score"), gap_to_2nd=round(gap, 4),
            top2_title=items[1].get("title") if len(items) > 1 else "",
            top3_titles=" | ".join(str(x.get("title")) for x in items[:3]),
            top1_correct=is_correct(top1.get("title"), names),
            top3_correct=any(is_correct(x.get("title"), names) for x in items[:3]),
            similarity_only_title=by_sim.get("title"),
            similarity_only_correct=is_correct(by_sim.get("title"), names),
            confidence_bucket=confidence_bucket(sim1, gap), error="",
        )
        rows.append(row)
        print(f"[{i}/{len(samples)}] {s['image']:<34} top1={row['top1_title']!s:<26} "
              f"correct={row['top1_correct']}  sim={row['top1_similarity']}  gap={row['gap_to_2nd']}")

    done = [r for r in rows if not r.get("error")]
    n = len(done)
    correct = [r for r in done if r["top1_correct"]]
    wrong = [r for r in done if not r["top1_correct"]]
    buckets = {}
    for b in ("high", "medium", "low"):
        sub = [r for r in done if r["confidence_bucket"] == b]
        buckets[b] = {"images": len(sub), "top1_correct": sum(r["top1_correct"] for r in sub)}
    summary = {
        "images": len(samples), "evaluated": n,
        "top1_accuracy": f"{len(correct)}/{n}", "top3_accuracy": f"{sum(r['top3_correct'] for r in done)}/{n}",
        "top1_accuracy_similarity_only_no_reranker": f"{sum(r['similarity_only_correct'] for r in done)}/{n}",
        "labels_with_no_kb_match": no_kb_match,
        "top1_similarity": {
            "min": min(r["top1_similarity"] for r in done), "median": statistics.median(r["top1_similarity"] for r in done),
            "max": max(r["top1_similarity"] for r in done)} if done else None,
        "median_top1_similarity_correct": statistics.median(r["top1_similarity"] for r in correct) if correct else None,
        "median_top1_similarity_wrong": statistics.median(r["top1_similarity"] for r in wrong) if wrong else None,
        "confidence_thresholds_in_main_py": {
            "high_similarity": HIGH_CONFIDENCE_SIMILARITY, "medium_similarity": MEDIUM_CONFIDENCE_SIMILARITY,
            "high_gap": HIGH_CONFIDENCE_GAP, "medium_gap": MEDIUM_CONFIDENCE_GAP},
        "confidence_buckets": buckets,
        "wrong_images": [f"{r['image']} -> {r['top1_title']}" for r in wrong],
        "errors": [r["image"] for r in rows if r.get("error")],
    }
    fields = ["image", "expected_entity", "top1_title", "top1_correct", "top3_correct", "top1_similarity",
              "gap_to_2nd", "top1_rerank", "top2_title", "top3_titles", "similarity_only_title",
              "similarity_only_correct", "confidence_bucket", "error"]
    with open(OUTPUT / "retrieval_only_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "retrieval_only_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved to {OUTPUT}")


if __name__ == "__main__":
    main()
