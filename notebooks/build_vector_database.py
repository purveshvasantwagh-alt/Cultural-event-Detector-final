import json
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from retrieval.embedder import CLIPEmbedder
from retrieval.faiss_manager import FAISSManager
from utils.config import DATA_PATH, FAISS_INDEX_PATH, METADATA_PATH, PROCESSED_DATA_DIR


CULTURAL_CHUNKS_PATH = os.path.join(PROCESSED_DATA_DIR, "cultural_chunks.json")
EMBEDDINGS_PATH = os.path.join(PROCESSED_DATA_DIR, "embeddings.npy")
METADATA_JSON_PATH = os.path.join(PROCESSED_DATA_DIR, "metadata.json")

SAFE_FIELDS = {
    "id",
    "source_id",
    "title",
    "country",
    "region",
    "facet",
    "culture",
    "entity_aliases",
    "keywords",
    "visual_cues",
    "associated_objects",
    "associated_colors",
    "disambiguation_notes",
    "confusable_with",
    "high_risk",
}

LIST_FIELDS = {
    "entity_aliases",
    "keywords",
    "visual_cues",
    "associated_objects",
    "associated_colors",
    "disambiguation_notes",
    "confusable_with",
}

HIGH_RISK_NOTES = {
    "kimono": [
        "Do not confuse with hanbok or qipao.",
        "Look for a T-shaped robe and obi belt.",
    ],
    "hanbok": [
        "Do not confuse with kimono or qipao.",
        "Look for a jeogori jacket and chima skirt.",
    ],
    "qipao": [
        "Do not confuse with kimono or hanbok.",
        "Look for a fitted silhouette and mandarin collar.",
    ],
    "whirling dervishes": [
        "Do not confuse with generic spinning dance or belly dance.",
        "Look for Mevlevi Sufi whirling and long white robes.",
    ],
    "mate sharing": [
        "Do not confuse with a regular tea cup or kettle.",
        "Look for a mate gourd and a metal bombilla straw.",
    ],
    "turkish coffee": [
        "Do not confuse with generic coffee service.",
        "Look for a cezve pot and a small demitasse cup.",
    ],
    "tea ceremony": [
        "Do not confuse with ordinary tea serving.",
        "Look for chanoyu, matcha bowl, and bamboo whisk.",
    ],
    "buddhist prayer flags": [
        "Do not confuse with kites or streamers.",
        "Look for flags strung outdoors in rows.",
    ],
    "inukshuk": [
        "Do not confuse with a random stone pile.",
        "Look for an Inuit stone landmark used for navigation or communication.",
    ],
    "peking opera": [
        "Do not confuse with generic stage performance.",
        "Look for painted facial makeup and stylized costumes.",
    ],
    "pysanka eggs": [
        "Do not confuse with ordinary decorated Easter eggs.",
        "Look for Ukrainian wax-resist egg decoration.",
    ],
    "ramadan": [
        "Do not guess from mosque imagery alone.",
        "Look for prayer, fasting, iftar, or Ramadan-specific context.",
    ],
    "eid al-fitr": [
        "Do not confuse with Ramadan generally.",
        "Look for Eid prayer gathering or celebration cues.",
    ],
    "tango": [
        "Do not confuse with generic dancing.",
        "Look for close embrace and Argentine dance posture.",
    ],
    "yoruba festival": [
        "Do not collapse into generic African dress.",
        "Look for Egungun or orisha traditions and Yoruba ceremonial details.",
    ],
    "aso oke": [
        "Do not confuse with Maasai beadwork or generic African clothing.",
        "Look for Yoruba handwoven ceremonial fabric.",
    ],
    "kente cloth": [
        "Do not confuse with generic African print fabric.",
        "Look for Ashanti or Ghanaian strip-woven cloth.",
    ],
    "lavash bread": [
        "Do not confuse with tortillas unless the context strongly supports it.",
        "Look for Armenian flatbread tradition cues.",
    ],
    "pho": [
        "Do not confuse with generic noodle soup.",
        "Look for Vietnamese bowl-of-noodles cues.",
    ],
    "carnival in brazil": [
        "Do not confuse with Day of the Dead.",
        "Look for samba parade and Brazilian carnival cues.",
    ],
    "navratri": [
        "Do not confuse with generic dance festival.",
        "Look for Garba or Dandiya cues and Indian festival context.",
    ],
    "nowruz": [
        "Do not confuse with ordinary table decoration.",
        "Look for Haft-Seen items such as sprouts, eggs, goldfish, or coins.",
    ],
    "obon festival": [
        "Do not confuse with generic Japanese festival.",
        "Look for ancestor-spirits context, lanterns, and Bon Odori cues.",
    ],
    "sami gákti": [
        "Do not confuse with generic traditional clothing.",
        "Look for Sámi regional dress patterns and strong northern identity cues.",
    ],
}


def _clean_text(text: Any) -> str:
    return " ".join(str(text or "").strip().split())


def _sanitize_json_text(text: str) -> str:
    text = text.replace("\\'", "'")
    text = json.dumps(json.loads(text), ensure_ascii=False)
    return text


def _to_list(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [_clean_text(v) for v in value if _clean_text(v)]
    if isinstance(value, str):
        v = _clean_text(value)
        return [v] if v else []
    v = _clean_text(value)
    return [v] if v else []


def _dedupe_list(values: List[str]) -> List[str]:
    out = []
    seen = set()
    for v in values:
        key = _clean_text(v).lower()
        if key and key not in seen:
            seen.add(key)
            out.append(_clean_text(v))
    return out


def _join_limited(values, limit: int) -> str:
    return ", ".join(_to_list(values)[:limit])


def load_cultural_data(json_path: str) -> List[Dict[str, Any]]:
    with open(json_path, "r", encoding="utf-8") as f:
        raw = f.read()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        fixed = _sanitize_json_text(raw)
        data = json.loads(fixed)

    if not isinstance(data, list):
        raise ValueError("data/cultural_knowledge.json must contain a list of records.")
    return data


def stable_doc_id(item: Dict[str, Any], fallback_index: int) -> str:
    if item.get("id") is not None:
        value = _clean_text(item["id"])
        if value:
            return value

    title = _clean_text(item.get("title", f"item_{fallback_index}"))
    slug = title.lower().replace(" ", "_")
    slug = "".join(ch for ch in slug if ch.isalnum() or ch == "_")
    return slug or f"item_{fallback_index}"


def _safe_record(item: Dict[str, Any], idx: int) -> Dict[str, Any]:
    """
    Keep only retrieval-safe metadata.
    This deliberately excludes any answer-like fields such as:
    text, description, answer, canonical_answer, response, output, prompt, etc.
    """
    cleaned: Dict[str, Any] = {}

    # Copy only the fields we explicitly allow.
    for key in SAFE_FIELDS:
        if key in item:
            cleaned[key] = item.get(key)

    # Normalize scalar fields.
    for key in ["title", "country", "region", "facet", "culture", "id", "source_id"]:
        if key in cleaned:
            cleaned[key] = _clean_text(cleaned[key])

    # Normalize list fields.
    for key in LIST_FIELDS:
        cleaned[key] = _dedupe_list(_to_list(cleaned.get(key)))

    # Ensure an ID exists.
    if not cleaned.get("id"):
        cleaned["id"] = stable_doc_id(item, idx)

    if not cleaned.get("source_id"):
        cleaned["source_id"] = str(cleaned["id"])

    # Add safe disambiguation notes for high-risk entries.
    title_key = _clean_text(cleaned.get("title", "")).lower()
    if title_key in HIGH_RISK_NOTES:
        existing_notes = cleaned.get("disambiguation_notes", [])
        merged = []
        seen = set()
        for note in existing_notes + HIGH_RISK_NOTES[title_key]:
            note_clean = _clean_text(note)
            note_key = note_clean.lower()
            if note_clean and note_key not in seen:
                seen.add(note_key)
                merged.append(note_clean)
        cleaned["disambiguation_notes"] = merged
        cleaned["high_risk"] = True
        cleaned["confusable_with"] = _dedupe_list(_to_list(cleaned.get("confusable_with")))
    else:
        cleaned["high_risk"] = bool(cleaned.get("high_risk", False))

    return cleaned


def _compose_identity_text(item: Dict[str, Any]) -> str:
    title = item.get("title", "")
    country = item.get("country", "")
    region = item.get("region", "")
    facet = item.get("facet", "")
    culture = item.get("culture", "")
    aliases = _join_limited(item.get("entity_aliases"), 8)
    notes = _join_limited(item.get("disambiguation_notes"), 4)

    parts = [
        f"Title: {title}",
        f"Country: {country}",
        f"Region: {region}",
        f"Facet: {facet}",
        f"Culture: {culture}",
        f"Aliases: {aliases}",
        f"Disambiguation Notes: {notes}",
    ]
    return _clean_text(" | ".join(part for part in parts if part.strip()))


def _compose_visual_text(item: Dict[str, Any]) -> str:
    visual_cues = _join_limited(item.get("visual_cues"), 8)
    associated_objects = _join_limited(item.get("associated_objects"), 8)
    associated_colors = _join_limited(item.get("associated_colors"), 6)

    parts = [
        f"Visual Cues: {visual_cues}",
        f"Objects: {associated_objects}",
        f"Colors: {associated_colors}",
    ]
    return _clean_text(" | ".join(part for part in parts if part.strip()))


def _compose_context_text(item: Dict[str, Any]) -> str:
    keywords = _join_limited(item.get("keywords"), 10)
    notes = _join_limited(item.get("disambiguation_notes"), 4)
    visual_cues = _join_limited(item.get("visual_cues"), 6)
    associated_objects = _join_limited(item.get("associated_objects"), 6)

    parts = [
        f"Keywords: {keywords}",
        f"Disambiguation Notes: {notes}",
        f"Visual Cues: {visual_cues}",
        f"Associated Objects: {associated_objects}",
    ]
    return _clean_text(" | ".join(part for part in parts if part.strip()))


def prepare_chunk_records(data: List[Dict[str, Any]]) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Build multiple focused views per item.

    The embedded text is intentionally kept label-safe for the prompt path:
    no canonical answer text and no raw answer-like fields are embedded.
    """
    chunk_texts: List[str] = []
    chunk_records: List[Dict[str, Any]] = []

    view_builders = [
        ("identity", _compose_identity_text),
        ("visual", _compose_visual_text),
        ("context", _compose_context_text),
    ]

    for idx, item in enumerate(data, start=1):
        safe_item = _safe_record(item, idx)
        doc_id = safe_item["id"]

        views = []
        for view_name, builder in view_builders:
            text = builder(safe_item)
            if text:
                views.append((view_name, text))

        if not views:
            continue

        for view_index, (view_name, search_text) in enumerate(views):
            metadata = dict(safe_item)
            metadata.update(
                {
                    "chunk_id": f"{doc_id}_{view_name}_{view_index}",
                    "view_type": view_name,
                    "chunk_index": view_index,
                    "num_chunks": len(views),
                    "search_text": search_text,
                    "composite_text": search_text,
                }
            )

            chunk_texts.append(search_text)
            chunk_records.append(metadata)

    return chunk_texts, chunk_records


def save_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def build_vector_database():
    print("\n[INFO] Loading cultural dataset...\n")
    data = load_cultural_data(DATA_PATH)
    print(f"[INFO] Loaded {len(data)} raw entries.")

    print("\n[INFO] Building focused cultural records...\n")
    chunk_texts, chunk_records = prepare_chunk_records(data)
    print(f"[INFO] Created {len(chunk_texts)} focused records from {len(data)} items.")

    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    save_json(CULTURAL_CHUNKS_PATH, chunk_records)
    save_json(METADATA_JSON_PATH, chunk_records)

    print("\n[INFO] Loading CLIP embedder...\n")
    embedder = CLIPEmbedder()

    print("\n[INFO] Generating text embeddings...\n")
    if len(chunk_texts) == 0:
        raise ValueError("No cultural text records were created. Check the input data.")

    batch_size = 16
    embedding_batches = []

    for start in range(0, len(chunk_texts), batch_size):
        batch_texts = chunk_texts[start:start + batch_size]
        batch_embeddings = embedder.embed_text_batch(batch_texts)
        embedding_batches.append(batch_embeddings)
        print(f"[INFO] Embedded {min(start + batch_size, len(chunk_texts))}/{len(chunk_texts)} records")

    embeddings = np.vstack(embedding_batches).astype(np.float32)

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")

    np.save(EMBEDDINGS_PATH, embeddings)
    print(f"[INFO] Saved embeddings to: {EMBEDDINGS_PATH}")

    print("\n[INFO] Initializing vector manager...\n")
    vector_db = FAISSManager()

    print("\n[INFO] Adding vectors...\n")
    vector_db.add_vectors(
        vectors=embeddings,
        metadata=chunk_records
    )

    print("\n[INFO] Saving vector database...\n")
    vector_db.save()

    print("\n[SUCCESS] Vector database created.")
    print(f"[INFO] FAISS Index: {FAISS_INDEX_PATH}")
    print(f"[INFO] Metadata: {METADATA_PATH}")
    print(f"[INFO] Processed chunks: {CULTURAL_CHUNKS_PATH}")
    print(f"[INFO] Processed embeddings: {EMBEDDINGS_PATH}")
    print(f"[INFO] Processed metadata: {METADATA_JSON_PATH}")


if __name__ == "__main__":
    build_vector_database()