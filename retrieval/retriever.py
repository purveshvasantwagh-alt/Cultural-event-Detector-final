from typing import Any, Dict, List, Optional

from retrieval.embedder import CLIPEmbedder
from retrieval.faiss_manager import FAISSManager
from retrieval.reranker import CulturalReranker
from utils.config import (
    MAX_RETRIEVAL_CONTEXT_CHARS,
    MAX_RETRIEVAL_CONTEXT_ITEMS,
    TOP_K_RETRIEVAL,
)


class CulturalRetriever:
    """
    Semantic cultural knowledge retriever.

    Fairness policy:
    - retrieve from the actual image embedding
    - do not use filename hints
    - do not use question-based lexical harvesting
    - do not boost candidates using question text

    This version keeps retrieval image-first, but gives the generator
    richer disambiguation context so close cultural pairs are less likely
    to collapse into the wrong label.
    """

    VIEW_PRIORITY = {
        "identity": 3,
        "visual": 2,
        "context": 1,
    }

    VIEW_BONUS = {
        "identity": 0.03,
        "visual": 0.015,
        "context": 0.0,
    }

    def __init__(self):
        print("\n[INFO] Initializing retriever...")

        self.embedder = CLIPEmbedder()
        self.faiss_manager = FAISSManager()
        self.faiss_manager.load()
        self.reranker = CulturalReranker()
        self.metadata = list(getattr(self.faiss_manager, "metadata", []))

        print("[INFO] Retriever ready.")

    @staticmethod
    def _as_list(value) -> List[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        if isinstance(value, str):
            v = value.strip()
            return [v] if v else []
        return [str(value).strip()]

    @staticmethod
    def _truncate(text: str, max_chars: int) -> str:
        text = (text or "").strip()
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3].rstrip() + "..."

    @staticmethod
    def _source_key(item: Dict[str, Any]) -> str:
        return str(
            item.get("source_id")
            or item.get("id")
            or item.get("title")
            or item.get("chunk_id")
            or ""
        )

    @classmethod
    def _view_priority(cls, item: Dict[str, Any]) -> int:
        return cls.VIEW_PRIORITY.get(str(item.get("view_type", "")).lower(), 0)

    @classmethod
    def _view_bonus(cls, item: Dict[str, Any]) -> float:
        return float(cls.VIEW_BONUS.get(str(item.get("view_type", "")).lower(), 0.0))

    @staticmethod
    def _safe_text(value: Any) -> str:
        return str(value or "").strip()

    def create_query_embedding(
        self,
        question: str,
        image_path: Optional[str] = None,
        use_image_for_retrieval: bool = True
    ):
        if image_path and use_image_for_retrieval:
            return self.embedder.embed_multimodal_query(
                question=question,
                image_path=image_path
            )

        return self.embedder.embed_text(question)

    def _dedupe_candidates(self, vector_results) -> List[Dict[str, Any]]:
        best_by_source: Dict[str, Dict[str, Any]] = {}

        for result in vector_results:
            metadata = dict(result["metadata"])
            distance = float(result["distance"])
            # FAISSManager.search returns the cosine similarity directly.
            # Keep that score; converting from 1 - cosine with 1/(1+d)
            # changes the scale and makes confidence thresholds inaccurate.
            similarity_score = float(result.get("similarity_score", 0.0))

            metadata["distance"] = round(distance, 4)
            metadata["similarity_score"] = round(similarity_score, 4)

            source_key = self._source_key(metadata)
            if not source_key:
                source_key = metadata.get("chunk_id", metadata.get("title", "unknown"))

            metadata["_view_priority"] = self._view_priority(metadata)
            metadata["_view_bonus"] = self._view_bonus(metadata)

            current = best_by_source.get(source_key)
            if current is None:
                best_by_source[source_key] = metadata
                continue

            current_similarity = float(current.get("similarity_score", 0.0) or 0.0)
            current_priority = int(current.get("_view_priority", 0) or 0)
            current_bonus = float(current.get("_view_bonus", 0.0) or 0.0)
            current_effective = current_similarity + current_bonus

            candidate_similarity = float(metadata.get("similarity_score", 0.0) or 0.0)
            candidate_priority = int(metadata.get("_view_priority", 0) or 0)
            candidate_bonus = float(metadata.get("_view_bonus", 0.0) or 0.0)
            candidate_effective = candidate_similarity + candidate_bonus

            if candidate_effective > current_effective + 1e-6:
                best_by_source[source_key] = metadata
            elif abs(candidate_effective - current_effective) <= 1e-6 and candidate_priority > current_priority:
                best_by_source[source_key] = metadata

        deduped = list(best_by_source.values())
        for item in deduped:
            item.pop("_view_priority", None)
            item.pop("_view_bonus", None)

        return deduped

    def retrieve(
        self,
        question: str,
        image_path: Optional[str] = None,
        top_k: int = TOP_K_RETRIEVAL,
        use_image_for_retrieval: bool = True
    ):
        query_embedding = self.create_query_embedding(
            question=question,
            image_path=image_path,
            use_image_for_retrieval=use_image_for_retrieval
        )

        if not self.metadata:
            return []

        search_k = len(self.metadata)

        vector_results = self.faiss_manager.search(
            query_vector=query_embedding,
            top_k=search_k
        )

        if not vector_results:
            return []

        merged = self._dedupe_candidates(vector_results)

        if not merged:
            return []

        reranked_results = self.reranker.rerank_results(
            question=question,
            retrieved_results=merged,
            top_k=top_k
        )

        return reranked_results

    def build_context(self, retrieved_results):
        """
        Keep context compact, but rich enough to disambiguate close cultural pairs.
        This deliberately does not use filename hints or question text.
        """
        if not retrieved_results:
            return "No relevant cultural context found."

        context_parts = []

        for idx, item in enumerate(retrieved_results[:MAX_RETRIEVAL_CONTEXT_ITEMS], start=1):
            title = self._safe_text(item.get("title"))
            country = self._safe_text(item.get("country"))
            region = self._safe_text(item.get("region"))
            facet = self._safe_text(item.get("facet"))
            culture = self._safe_text(item.get("culture"))
            view_type = self._safe_text(item.get("view_type"))
            high_risk = bool(item.get("high_risk"))

            aliases = self._as_list(item.get("entity_aliases"))
            keywords = self._as_list(item.get("keywords"))
            visual_cues = self._as_list(item.get("visual_cues"))
            associated_objects = self._as_list(item.get("associated_objects"))
            associated_colors = self._as_list(item.get("associated_colors"))
            disambiguation_notes = self._as_list(item.get("disambiguation_notes"))
            confusable_with = self._as_list(item.get("confusable_with"))

            context_lines = [
                f"CULTURAL ENTRY {idx}",
            ]

            if title:
                context_lines.append(f"Title: {title}")
            if country:
                context_lines.append(f"Country: {country}")
            if region:
                context_lines.append(f"Region: {region}")
            if facet:
                context_lines.append(f"Facet: {facet}")
            if culture:
                context_lines.append(f"Culture: {culture}")
            if view_type:
                context_lines.append(f"View Type: {view_type}")
            if high_risk:
                context_lines.append("High Risk: True")

            if aliases:
                context_lines.append(f"Aliases: {self._truncate(', '.join(aliases[:8]), 220)}")
            if disambiguation_notes:
                context_lines.append(
                    f"Disambiguation Notes: {self._truncate('; '.join(disambiguation_notes[:4]), 280)}"
                )
            if confusable_with:
                context_lines.append(f"Confusable With: {self._truncate(', '.join(confusable_with[:8]), 220)}")

            context_lines.extend([
                f"Keywords: {self._truncate(', '.join(keywords[:8]) if keywords else 'None', 220)}",
                f"Visual Cues: {self._truncate(', '.join(visual_cues[:6]) if visual_cues else 'None', 280)}",
                f"Associated Objects: {self._truncate(', '.join(associated_objects[:6]) if associated_objects else 'None', 220)}",
                f"Associated Colors: {self._truncate(', '.join(associated_colors[:6]) if associated_colors else 'None', 120)}",
            ])

            context_parts.append("\n".join(context_lines).strip())

        context = "\n\n".join(context_parts)
        return self._truncate(context, MAX_RETRIEVAL_CONTEXT_CHARS)

    def retrieve_context(
        self,
        question: str,
        image_path: Optional[str] = None,
        top_k: int = TOP_K_RETRIEVAL,
        use_image_for_retrieval: bool = True
    ):
        retrieved_results = self.retrieve(
            question=question,
            image_path=image_path,
            top_k=top_k,
            use_image_for_retrieval=use_image_for_retrieval
        )

        context = self.build_context(retrieved_results)

        return {
            "retrieved_results": retrieved_results,
            "context": context,
            "best_match": retrieved_results[0] if retrieved_results else None
        }


if __name__ == "__main__":
    retriever = CulturalRetriever()

    question = "What does the festival of colors symbolize?"
    results = retriever.retrieve_context(
        question=question,
        image_path=None,
        top_k=3,
        use_image_for_retrieval=False
    )

    print("\n==============================")
    print("RETRIEVED CULTURAL KNOWLEDGE")
    print("==============================\n")

    for idx, item in enumerate(results["retrieved_results"], start=1):
        print(f"\nRESULT {idx}")
        print(f"Title: {item.get('title')}")
        print(f"Country: {item.get('country')}")
        print(f"Similarity: {item.get('similarity_score')}")
        print(f"Rerank: {item.get('rerank_score')}")

    print("\n==============================")
    print("FORMATTED CONTEXT")
    print("==============================\n")
    print(results["context"])
