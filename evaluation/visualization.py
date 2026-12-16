import os
from collections import Counter
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_results(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Results file not found: {csv_path}")
    return pd.read_csv(csv_path)


def _safe_len(value) -> int:
    return len(str(value or ""))


def _save(fig, output_path: str):
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _shorten(label: str, width: int = 42) -> str:
    label = str(label)
    if len(label) <= width:
        return label
    return textwrap.shorten(label, width=width, placeholder="…")


def plot_answer_length_comparison(df: pd.DataFrame, output_path: str) -> None:
    baseline_lengths = df["baseline_answer"].fillna("").apply(_safe_len)
    rag_lengths = df["rag_answer"].fillna("").apply(_safe_len)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(
        [baseline_lengths, rag_lengths],
        labels=["Baseline", "RAG"]
    )
    ax.set_ylabel("Answer length (characters)")
    ax.set_title("Baseline vs RAG Answer Lengths")
    _save(fig, output_path)


def plot_average_answer_length(df: pd.DataFrame, output_path: str) -> None:
    baseline_mean = df["baseline_answer"].fillna("").apply(_safe_len).mean()
    rag_mean = df["rag_answer"].fillna("").apply(_safe_len).mean()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(["Baseline", "RAG"], [baseline_mean, rag_mean])
    ax.set_ylabel("Average length (characters)")
    ax.set_title("Average Answer Length")
    _save(fig, output_path)


def plot_improvement_frequency(df: pd.DataFrame, output_path: str) -> None:
    if "improvements" not in df.columns:
        return

    counter = Counter()

    for value in df["improvements"].fillna(""):
        text = str(value).strip()
        if not text:
            counter["No obvious improvements"] += 1
            continue

        parts = [p.strip() for p in text.split("|") if p.strip()]
        if not parts:
            counter["No obvious improvements"] += 1
        else:
            for part in parts:
                counter[part] += 1

    if not counter:
        return

    labels = [_shorten(k, 50) for k in counter.keys()]
    counts = list(counter.values())

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(labels, counts)
    ax.set_xlabel("Count")
    ax.set_title("Improvement Observations Frequency")
    ax.invert_yaxis()
    _save(fig, output_path)


def plot_context_length_distribution(df: pd.DataFrame, output_path: str) -> None:
    if "retrieved_context" not in df.columns:
        return

    context_lengths = df["retrieved_context"].fillna("").apply(_safe_len)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(context_lengths, bins=10)
    ax.set_xlabel("Retrieved context length (characters)")
    ax.set_ylabel("Frequency")
    ax.set_title("Retrieved Context Length Distribution")
    _save(fig, output_path)


def plot_score_columns_if_available(df: pd.DataFrame, output_path: str) -> None:
    cols = ["baseline_overall_score", "rag_overall_score"]

    if not all(c in df.columns for c in cols):
        return

    baseline_mean = pd.to_numeric(df["baseline_overall_score"], errors="coerce").mean()
    rag_mean = pd.to_numeric(df["rag_overall_score"], errors="coerce").mean()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(["Baseline", "RAG"], [baseline_mean, rag_mean])
    ax.set_ylabel("Average overall score")
    ax.set_title("Average Evaluation Score")
    _save(fig, output_path)


def plot_entity_accuracy(df: pd.DataFrame, output_path: str) -> None:
    if "rag_entity_hit" not in df.columns:
        return

    rag_hits = pd.to_numeric(df["rag_entity_hit"], errors="coerce").fillna(0).sum()
    baseline_hits = pd.to_numeric(df["baseline_entity_hit"], errors="coerce").fillna(0).sum()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(["Baseline", "RAG"], [baseline_hits, rag_hits])
    ax.set_ylabel("Exact entity matches")
    ax.set_title("Entity-Level Accuracy")
    _save(fig, output_path)


def create_all_visualizations(csv_path: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    df = load_results(csv_path)

    plot_answer_length_comparison(
        df,
        os.path.join(output_dir, "answer_lengths_boxplot.png")
    )

    plot_average_answer_length(
        df,
        os.path.join(output_dir, "average_answer_length.png")
    )

    plot_improvement_frequency(
        df,
        os.path.join(output_dir, "improvement_frequency.png")
    )

    plot_context_length_distribution(
        df,
        os.path.join(output_dir, "retrieved_context_lengths.png")
    )

    plot_score_columns_if_available(
        df,
        os.path.join(output_dir, "average_scores.png")
    )

    plot_entity_accuracy(
        df,
        os.path.join(output_dir, "entity_accuracy.png")
    )

    print(f"[INFO] Visualizations saved to: {output_dir}")


if __name__ == "__main__":
    results_csv = os.path.join("evaluation", "results", "experiment_results.csv")
    output_dir = os.path.join("evaluation", "results", "plots")
    create_all_visualizations(results_csv, output_dir)