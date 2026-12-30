"""Image-only retrieval: rank knowledge-base entries by CLIP cosine similarity.

No reranker and no hand-written boosts. Each entry is stored as several text chunks;
an entry's score is the similarity of its best chunk. The question and the file name
are never used for ranking.
"""
from typing import Any, Dict, List

from retrieval.embedder import CLIPEmbedder
from retrieval.faiss_manager import FAISSManager
from utils.config import MAX_RETRIEVAL_CONTEXT_CHARS, TOP_K_RETRIEVAL


def _as_list(value) -> List[str]:
    if not value:
        return []
    values = value if isinstance(value, list) else [value]
    return [str(v).strip() for v in values if str(v).strip()]


class CulturalRetriever:
    def __init__(self):
        self.embedder = CLIPEmbedder()
        self.faiss_manager = FAISSManager()
        self.faiss_manager.load()
        self.metadata = list(self.faiss_manager.metadata)
        if not self.metadata:
            raise RuntimeError("Vector store is empty. Run: python notebooks/build_vector_database.py")

    def retrieve(self, image_path: str, top_k: int = TOP_K_RETRIEVAL) -> List[Dict[str, Any]]:
        query = self.embedder.embed_image(image_path)
        # search() returns every chunk, highest similarity first
        hits = self.faiss_manager.search(query_vector=query, top_k=len(self.metadata))
        entries: Dict[str, Dict[str, Any]] = {}
        for hit in hits:
            item = dict(hit["metadata"])
            key = str(item.get("source_id") or item.get("id") or item.get("title"))
            if key not in entries:  # the first chunk seen is the entry's best one
                item["similarity_score"] = round(float(hit["similarity_score"]), 4)
                entries[key] = item
        return list(entries.values())[:top_k]

    def build_context(self, results) -> str:
        """The exact reference text given to LLaVA: names and visual facts, no internal labels."""
        blocks = []
        for item in results:
            country = str(item.get("country") or "").strip()
            lines = [f"Name: {item.get('title')}" + (f" ({country})" if country else "")]
            cues = _as_list(item.get("visual_cues"))[:4]
            notes = _as_list(item.get("disambiguation_notes"))[:3]
            if cues:
                lines.append("Often seen: " + "; ".join(cues))
            if notes:
                lines.append("Notes: " + " ".join(n.rstrip(".") + "." for n in notes))
            blocks.append("\n".join(lines)[: MAX_RETRIEVAL_CONTEXT_CHARS // 3])
        return "\n\n".join(blocks)
