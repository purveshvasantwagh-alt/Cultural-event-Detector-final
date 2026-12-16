import json
from pathlib import Path

ROOT = Path("/content/drive/MyDrive/culture-aware-multimodal-rag")
FILES = [
    ROOT / "data" / "processed" / "metadata.json",
    ROOT / "data" / "processed" / "cultural_chunks.json",
]

# These are the keys that should never appear in processed retrieval files.
STRICT_FORBIDDEN_KEYS = {
    "answer",
    "canonical_answer",
    "ground_truth",
    "label",
    "prediction",
    "predicted_answer",
    "model_answer",
    "rag_answer",
    "baseline_answer",
    "response",
    "generated_text",
    "completion",
    "prompt",
    "output",
    "rationale",
    "explanation",
    "summary",
    "caption",
    "symbolism",
    "meaning",
    "religious_significance",
    "cultural_significance",
    "historical_background",
    "festival_description",
    "text_answer",
}

# These are not hard failures, but they are worth reviewing if present.
REVIEW_KEYS = {
    "text",
    "description",
    "source_text",
}

def walk(obj, path="root"):
    hits = []

    if isinstance(obj, dict):
        for key, value in obj.items():
            key_l = str(key).strip().lower()

            if key_l in STRICT_FORBIDDEN_KEYS:
                hits.append(("FORBIDDEN_KEY", path, key))

            if key_l in REVIEW_KEYS:
                hits.append(("REVIEW_KEY", path, key))

            hits.extend(walk(value, f"{path}.{key}"))

    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            hits.extend(walk(value, f"{path}[{i}]"))

    return hits

def scan_file(path: Path):
    print("\n" + "=" * 80)
    print(f"SCANNING: {path}")
    print("=" * 80)

    if not path.exists():
        print("[MISSING] file not found")
        return 0, 0

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    hits = walk(data)
    forbidden_hits = 0
    review_hits = 0

    for kind, location, key in hits:
        if kind == "FORBIDDEN_KEY":
            forbidden_hits += 1
            print(f"[FORBIDDEN] {location} -> {key}")
        elif kind == "REVIEW_KEY":
            review_hits += 1

    if review_hits:
        print(f"[INFO] Review-only keys found: {review_hits}")

    print(f"[SUMMARY] forbidden={forbidden_hits}, review={review_hits}")
    return forbidden_hits, review_hits

def main():
    total_forbidden = 0
    total_review = 0

    for file_path in FILES:
        f, r = scan_file(file_path)
        total_forbidden += f
        total_review += r

    print("\n" + "=" * 80)
    if total_forbidden == 0:
        print("[SUCCESS] No explicit answer-like keys found in processed files.")
    else:
        print(f"[WARNING] Found {total_forbidden} explicit answer-like keys.")
    print(f"[INFO] Review-only hits: {total_review}")
    print("=" * 80)

if __name__ == "__main__":
    main()