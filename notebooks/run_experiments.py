"""Run the manually verified baseline-versus-RAG image benchmark with LLaVA.

Usage (from the project folder, on a machine with a GPU, e.g. Colab T4):
    python notebooks/run_experiments.py --limit 3 --tag _smoke   # quick test on 3 images
    python notebooks/run_experiments.py                          # all 50 images
    python notebooks/run_experiments.py --resume                 # continue after a disconnect

Results go to results/. Progress is saved after every image, so a Colab
disconnect does not lose finished work.
"""
import argparse
import gc
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluator import CulturalEvaluator
from main import BASELINE_GENERATION_TOKENS, RAG_GENERATION_TOKENS, CultureAwareRAGSystem
from utils.config import DATA_PATH, TEST_IMAGE_DIR, VLM_MODEL_NAME, VLM_USE_4BIT
from vlm.llava_inference import LLaVAInference

BENCHMARK = PROJECT_ROOT / "evaluation" / "benchmark.json"
OUTPUT = PROJECT_ROOT / "results"
DEFAULT_QUESTION = "What cultural tradition, ritual, or symbolism is shown in this image?"
TOP_K = 3


def _tokens(text):
    text = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]+", " ", text).split()


def names_match(a, b):
    """Equal after normalising, or one name's words are all inside the other (2+ words)."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return False
    if ta == tb:
        return True
    if len(ta) >= 2 and set(ta) <= set(tb):
        return True
    return len(tb) >= 2 and set(tb) <= set(ta)


def _title(item):
    return str(item.get("title", "")) if isinstance(item, dict) else str(item)


def _jsonable(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def load_samples():
    payload = json.loads(BENCHMARK.read_text(encoding="utf-8-sig"))
    samples = payload.get("samples", [])
    if not samples:
        raise ValueError("Benchmark has no samples.")
    for sample in samples:
        if sample.get("annotation_status") != "verified":
            raise ValueError(f"Unverified benchmark label: {sample.get('image')}")
        name = sample.get("image", "")
        if not name or Path(name).name != name:
            raise ValueError(f"Invalid benchmark image name: {name!r}")
        if not sample.get("expected_entity"):
            raise ValueError(f"Missing expected_entity: {name}")
        if not (Path(TEST_IMAGE_DIR) / name).is_file():
            raise FileNotFoundError(Path(TEST_IMAGE_DIR) / name)
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first N images (smoke test)")
    parser.add_argument("--resume", action="store_true", help="skip images already saved in the partial file")
    parser.add_argument("--tag", default="", help="suffix for the output file names, e.g. _smoke")
    args = parser.parse_args()

    samples = load_samples()
    if args.limit:
        samples = samples[: args.limit]
    print(f"Loaded {len(samples)} verified benchmark images.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    partial_path = OUTPUT / f"experiment_partial{args.tag}.jsonl"
    rows, failures = [], []
    if args.resume and partial_path.exists():
        for line in partial_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        print(f"Resuming: {len(rows)} images already done.")
    elif partial_path.exists():
        partial_path.unlink()
    done = {r["image"] for r in rows}

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    print("Loading LLaVA and retrieval system; this may take a while.")
    model = LLaVAInference()
    system = CultureAwareRAGSystem(llava_agent=model)
    evaluator = CulturalEvaluator()

    for i, sample in enumerate(samples, 1):
        name = sample["image"]
        if name in done:
            continue
        question = sample.get("question") or DEFAULT_QUESTION
        names = [sample["expected_entity"]] + list(sample.get("expected_aliases", []))
        print(f"[{i}/{len(samples)}] {name}", flush=True)
        try:
            pair = system.compare_baseline_vs_rag(
                image_path=str(Path(TEST_IMAGE_DIR) / name), question=question, top_k=TOP_K
            )
            base, rag = pair["baseline"]["response"], pair["rag"]["response"]
            score = evaluator.evaluate({
                "baseline_answer": base,
                "rag_answer": rag,
                "expected_entity": sample["expected_entity"],
                "expected_aliases": sample.get("expected_aliases", []),
                "reference_answer": sample.get("reference_answer"),
            })
            titles = [_title(x) for x in (pair["rag"].get("retrieved_results") or [])[:TOP_K]]
            row = {
                "image": name, "expected_entity": sample["expected_entity"],
                "question": question, "baseline_answer": base, "rag_answer": rag,
                "retrieved_context": pair["rag"].get("retrieved_context", ""),
                "retrieved_titles": titles,
                "retrieved_top1_correct": bool(titles) and any(names_match(n, titles[0]) for n in names),
                "retrieval_only_hit": bool(titles) and evaluator.score_response(
                    titles[0], sample["expected_entity"], sample.get("expected_aliases", []))["f1_score"] == 1.0,
                "retrieval_confidence": _jsonable(pair["rag"].get("retrieval_confidence")),
                "baseline_scores": score["baseline_scores"],
                "rag_scores": score["rag_scores"], "delta": score["delta"],
            }
            rows.append(row)
            with open(partial_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception as exc:
            failures.append({"image": name, "error": str(exc)})
            print(f"ERROR on {name}: {exc}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def aggregate(key):
        values = [r[key] for r in rows]
        if not values:
            return {"entity_accuracy": None, "macro_precision": None,
                    "macro_recall": None, "macro_f1": None}
        n = len(values)
        return {
            "entity_accuracy": round(sum(v["f1_score"] == 1.0 for v in values) / n, 4),
            "macro_precision": round(sum(v["precision"] for v in values) / n, 4),
            "macro_recall": round(sum(v["recall"] for v in values) / n, 4),
            "macro_f1": round(sum(v["f1_score"] for v in values) / n, 4),
        }

    base_metrics, rag_metrics = aggregate("baseline_scores"), aggregate("rag_scores")
    n_rows = len(rows)
    base_hits = sum(r["baseline_scores"]["f1_score"] == 1.0 for r in rows)
    rag_hits = sum(r["rag_scores"]["f1_score"] == 1.0 for r in rows)
    summary = {
        "benchmark_samples": len(samples), "completed_samples": n_rows,
        "failed_samples": len(failures),
        "metric_note": "Exact match to expected entity or approved aliases; this does not score all factual details.",
        "baseline": base_metrics, "rag": rag_metrics,
        "entity_correct_counts": {"baseline": f"{base_hits}/{n_rows}", "rag": f"{rag_hits}/{n_rows}"},
        "rag_better_images": sum(r["delta"]["f1_score"] > 0 for r in rows),
        "tied_images": sum(r["delta"]["f1_score"] == 0 for r in rows),
        "baseline_better_images": sum(r["delta"]["f1_score"] < 0 for r in rows),
        "retrieval_top1_correct": f"{sum(r['retrieved_top1_correct'] for r in rows)}/{n_rows}",
        "rag_minus_baseline_macro_f1": round(rag_metrics["macro_f1"] - base_metrics["macro_f1"], 4)
            if rows else None,
        "settings": {
            "model": VLM_MODEL_NAME, "four_bit": VLM_USE_4BIT, "decoding": "greedy (do_sample=False)",
            "baseline_max_new_tokens": BASELINE_GENERATION_TOKENS, "rag_max_new_tokens": RAG_GENERATION_TOKENS,
            "retrieval_top_k": TOP_K, "knowledge_base_file": os.path.basename(DATA_PATH),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)",
        },
        "failures": failures,
    }
    tag = args.tag
    (OUTPUT / f"experiment_results{tag}.json").write_text(
        json.dumps({"summary": summary, "samples": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT / f"experiment_summary{tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    flat = [{
        "image": r["image"], "expected_entity": r["expected_entity"],
        "baseline_answer": r["baseline_answer"], "rag_answer": r["rag_answer"],
        "baseline_f1": r["baseline_scores"]["f1_score"], "rag_f1": r["rag_scores"]["f1_score"],
        "rag_minus_baseline_f1": r["delta"]["f1_score"],
        "retrieved_titles": " | ".join(r["retrieved_titles"]),
        "retrieved_top1_correct": r["retrieved_top1_correct"],
        "retrieval_confidence": json.dumps(r["retrieval_confidence"], ensure_ascii=False),
    } for r in rows]
    pd.DataFrame(flat).to_csv(OUTPUT / f"experiment_results{tag}.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(summary, indent=2))
    print(f"Results saved under: {OUTPUT}")


if __name__ == "__main__":
    main()
