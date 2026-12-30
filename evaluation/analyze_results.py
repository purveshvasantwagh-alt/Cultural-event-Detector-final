"""Turn a finished run into one readable report. No model needed.

    python evaluation/analyze_results.py

Reads   results/experiment_partial.jsonl (and results/previous_run/ for comparison)
Writes  results/RESULTS.md and results/analysis.json, and puts the headline tables
        into README.md between the RESULTS markers.

Every answer, old and new, is scored here with the same evaluator.
"""
import difflib
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.evaluator import CulturalEvaluator  # noqa: E402

NEAR_MISS = 0.84
# Near-miss matches rejected after reading the answer: the matched words are generic
# ("celebration", "a beaded necklace") and do not name the tradition.
REJECTED = {("holi.jpg", "base"), ("maasai_beadwork.jpg", "base"), ("songkran.jpg", "base"),
            ("tet_festival.jpg", "base"), ("tet_festival.jpg", "rag"),
            ("yoruba_festival_traditions.jpg", "base")}
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
LEAKS = ("reference notes", "compare the image with the notes", "often seen:", "as written")


def words(text):
    text = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]+", " ", text).split()


def near_miss(answer, names):
    """Return the text in the answer that is almost one of the names, else None."""
    found = words(answer)
    for name in names:
        parts = words(name)
        target = " ".join(parts)
        if len(target) < 4:
            continue
        for width in range(max(1, len(parts) - 1), len(parts) + 2):
            for i in range(len(found) - width + 1):
                candidate = " ".join(found[i:i + width])
                if difflib.SequenceMatcher(None, target, candidate).ratio() >= NEAR_MISS:
                    return candidate
    return None


def sign_test_p(a, b):
    n = a + b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(max(a, b), n + 1)) / 2 ** n)


def load(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def score(rows, bench, evaluator):
    out = []
    for r in rows:
        label = bench[r["image"]]
        names = [label["expected_entity"]] + label.get("expected_aliases", [])

        def hit(text):
            return evaluator.score_response(text, names[0], names[1:])["f1_score"] == 1.0

        x = {"image": r["image"], "expected": names[0], "top": (r["retrieved_titles"] or [""])[0],
             "conf": str(r["retrieval_confidence"]), "retrieval_ok": bool(r["retrieved_top1_correct"]),
             "base_answer": r["baseline_answer"], "rag_answer": r["rag_answer"]}
        x["ret"] = hit(x["top"])
        for key in ("base", "rag"):
            x[key] = hit(x[key + "_answer"])
            skip = x[key] or (r["image"], key) in REJECTED
            x[key + "_near"] = None if skip else near_miss(x[key + "_answer"], names)
        out.append(x)
    return out


def count(recs, key):
    return sum(bool(x[key]) for x in recs)


def paired(recs, a, b):
    """(images only a got right, images only b got right)"""
    return (sum(bool(x[a] and not x[b]) for x in recs), sum(bool(x[b] and not x[a]) for x in recs))


def mark(value):
    return "yes" if value else "no"


def main():
    folder = ROOT / "results"
    bench = {s["image"]: s for s in
             json.loads((ROOT / "evaluation" / "benchmark.json").read_text(encoding="utf-8-sig"))["samples"]}
    partial = folder / "experiment_partial.jsonl"
    if not partial.exists():
        sys.exit(f"{partial} not found. Run notebooks/run_experiments.py first.")
    evaluator = CulturalEvaluator()
    recs = score(load(partial), bench, evaluator)
    n = len(recs)
    for x in recs:
        x["base_tol"] = x["base"] or bool(x["base_near"])
        x["rag_tol"] = x["rag"] or bool(x["rag_near"])

    better, worse = paired(recs, "rag", "base")
    p = sign_test_p(better, worse)
    wrong = [x for x in recs if not x["retrieval_ok"]]
    head = [
        f"Images: {n}. A hit means the answer contains the expected name or an approved alias.", "",
        "| Approach | Strict hits | Allowing near-miss spelling |", "|---|---|---|",
        f"| Retrieval only (top title, no LLaVA) | {count(recs, 'ret')}/{n} | n/a |",
        f"| Baseline LLaVA (image only) | {count(recs, 'base')}/{n} | {count(recs, 'base_tol')}/{n} |",
        f"| RAG (retrieval + LLaVA) | {count(recs, 'rag')}/{n} | {count(recs, 'rag_tol')}/{n} |", "",
        f"**RAG against baseline (strict):** RAG only right on {better} images, baseline only right on {worse}, "
        f"same on {n - better - worse}. Exact sign test p = {p:.2g}.", "",
    ]
    gained, lost = paired(recs, "rag", "ret")
    head += [
        f"**RAG against retrieval only:** LLaVA named the entity where the top title was wrong on {gained} images, "
        f"and failed to name it where the top title was right on {lost}.",
    ]

    body = ["# Results of the run", ""] + head + ["", "## By retrieval confidence", "",
            "| Level | Images | Retrieval right | RAG hits | Baseline hits |", "|---|---|---|---|---|"]
    for level in ("high", "low", "none"):
        g = [x for x in recs if x["conf"] == level]
        body.append(f"| {level} | {len(g)} | {count(g, 'retrieval_ok')} | {count(g, 'rag')} | {count(g, 'base')} |")
    body += ["", "## When retrieval was wrong", "",
             "| Image | Expected | Top retrieved | RAG answer | RAG hit |", "|---|---|---|---|---|"]
    clean = lambda t: " ".join(str(t).split()).replace("|", "/")
    for x in wrong:
        body.append(f"| {x['image']} | {x['expected']} | {x['top']} | {clean(x['rag_answer'])} | {mark(x['rag'])} |")
    body += ["", "## RAG misses with correct retrieval", "",
             "| Image | Expected | RAG answer |", "|---|---|---|"]
    body += [f"| {x['image']} | {x['expected']} | {clean(x['rag_answer'])} |"
             for x in recs if x["retrieval_ok"] and not x["rag"]]
    leaked = [x["image"] for x in recs if any(m in x["rag_answer"].lower() for m in LEAKS)]
    body += ["", f"Answers that copied prompt wording: {len(leaked)} ({', '.join(leaked) or 'none'}).", ""]

    previous = folder / "previous_run" / "experiment_partial.jsonl"
    if previous.exists():
        old = score(load(previous), bench, evaluator)
        body += ["## Before and after", "",
                 "Both runs scored by the same evaluator (accents are now ignored). Besides the reranker and "
                 "thresholds, the prompts and repair step changed, so this compares two whole pipelines.", "",
                 "| Run | Retrieval top-1 | Baseline hits | RAG hits |", "|---|---|---|---|",
                 f"| Previous | {count(old, 'retrieval_ok')}/{len(old)} | {count(old, 'base')}/{len(old)} | {count(old, 'rag')}/{len(old)} |",
                 f"| This run | {count(recs, 'retrieval_ok')}/{n} | {count(recs, 'base')}/{n} | {count(recs, 'rag')}/{n} |", ""]

    body += ["## Near-miss spellings (not in the strict score; 6 generic matches rejected by hand)", "",
             "| Image | Expected | Approach | Matched text |", "|---|---|---|---|"]
    for x in recs:
        for key, label in (("base", "baseline"), ("rag", "RAG")):
            if x[key + "_near"]:
                body.append(f"| {x['image']} | {x['expected']} | {label} | {x[key + '_near']} |")
    body += ["", "## Every image", "",
             "| Image | Expected | Top retrieved | Confidence | Baseline hit | RAG hit |", "|---|---|---|---|---|---|"]
    body += [f"| {x['image']} | {x['expected']} | {x['top']} | {x['conf']} | {mark(x['base'])} | {mark(x['rag'])} |"
             for x in recs]

    (folder / "RESULTS.md").write_text("\n".join(body) + "\n", encoding="utf-8")
    summary = {"images": n, "retrieval_only": count(recs, "ret"), "baseline": count(recs, "base"),
               "rag": count(recs, "rag"), "rag_only": better, "baseline_only": worse, "sign_test_p": p}
    (folder / "analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if START in text and END in text:
        before, rest = text.split(START, 1)
        after = rest.split(END, 1)[1]
        readme.write_text(before + START + "\n" + "\n".join(head) + "\n" + END + after, encoding="utf-8")
    print("\n".join(head))
    print(f"\nSaved {folder / 'RESULTS.md'} and updated README.md")


if __name__ == "__main__":
    main()
