import os
import json
import pickle
from typing import List, Dict, Any

import numpy as np

from utils.config import (
    EMBEDDING_DIM,
    FAISS_INDEX_PATH,
    METADATA_PATH,
    PROCESSED_DATA_DIR,
)


class FAISSManager:
    """
    NumPy-backed vector manager with a FAISS-like interface.

    Uses cosine similarity for CLIP embeddings.
    """

    def __init__(self):
        self.vectors = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        self.metadata: List[Dict[str, Any]] = []
        print("[INFO] Vector manager initialized (NumPy backend).")

    # =====================================================
    # INTERNAL HELPERS
    # =====================================================

    @staticmethod
    def _ensure_2d_float32(vectors):
        arr = np.asarray(vectors, dtype=np.float32)

        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        if arr.ndim != 2:
            raise ValueError("Vectors must be a 1D or 2D array.")

        return arr

    @staticmethod
    def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1e-8
        return vectors / norms

    @staticmethod
    def _load_json_file(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _is_valid_store(self) -> bool:
        if self.vectors is None:
            return False
        if len(self.vectors) == 0:
            return False
        if len(self.vectors.shape) != 2:
            return False
        if self.vectors.shape[1] != EMBEDDING_DIM:
            return False
        if len(self.metadata) != len(self.vectors):
            return False
        return True

    # =====================================================
    # ADD VECTORS
    # =====================================================

    def add_vectors(self, vectors, metadata):
        vectors = self._ensure_2d_float32(vectors)

        if vectors.shape[1] != EMBEDDING_DIM:
            raise ValueError(
                f"Expected embedding dim {EMBEDDING_DIM}, got {vectors.shape[1]}"
            )

        if len(vectors) != len(metadata):
            raise ValueError("Number of vectors and metadata items must match.")

        vectors = self._normalize_rows(vectors)

        if len(self.vectors) == 0:
            self.vectors = vectors
        else:
            self.vectors = np.vstack([self.vectors, vectors])

        self.metadata.extend(metadata)

        print(f"[INFO] Added {len(vectors)} vectors.")
        print(f"[INFO] Total vectors now: {len(self.vectors)}")

    # =====================================================
    # SEARCH
    # =====================================================

    def search(self, query_vector, top_k=3):
        """
        Search the vector store using cosine similarity.

        Returns:
        - distance: 1 - cosine_similarity
        - similarity_score: cosine_similarity
        """
        if self.vectors is None or len(self.vectors) == 0:
            return []

        query_vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)

        if query_vector.shape[0] != EMBEDDING_DIM:
            raise ValueError(
                f"Expected query embedding dim {EMBEDDING_DIM}, got {query_vector.shape[0]}"
            )

        top_k = max(1, int(top_k))
        top_k = min(top_k, len(self.vectors))

        query_norm = np.linalg.norm(query_vector)
        if query_norm == 0:
            return []
        query_vector = query_vector / query_norm

        vectors = self._normalize_rows(self.vectors)

        similarity_scores = np.dot(vectors, query_vector)
        best_indices = np.argsort(-similarity_scores)[:top_k]

        results = []
        for idx in best_indices:
            sim = float(similarity_scores[idx])
            results.append(
                {
                    "distance": float(1.0 - sim),
                    "similarity_score": sim,
                    "metadata": self.metadata[idx],
                }
            )

        return results

    # =====================================================
    # SAVE INDEX
    # =====================================================

    def save(self):
        os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)

        payload = {
            "vectors": self._normalize_rows(self.vectors) if len(self.vectors) else self.vectors,
            "metadata": self.metadata,
            "embedding_dim": EMBEDDING_DIM,
        }

        with open(FAISS_INDEX_PATH, "wb") as f:
            pickle.dump(payload, f)

        with open(METADATA_PATH, "wb") as f:
            pickle.dump(self.metadata, f)

        print("[INFO] Vector store saved.")

    # =====================================================
    # LOAD INDEX
    # =====================================================

    def load(self):
        """
        Load vectors + metadata.

        Load order:
        1. Current pickle-based store at FAISS_INDEX_PATH
        2. Processed embeddings.npy + metadata.json
        3. Empty store if nothing is available
        """

        # 1) Pickle-backed store
        if os.path.exists(FAISS_INDEX_PATH):
            try:
                with open(FAISS_INDEX_PATH, "rb") as f:
                    payload = pickle.load(f)

                if isinstance(payload, dict) and "vectors" in payload:
                    vectors = np.asarray(payload["vectors"], dtype=np.float32)
                    metadata = payload.get("metadata", [])

                    if (
                        isinstance(metadata, list)
                        and vectors.ndim == 2
                        and vectors.shape[1] == EMBEDDING_DIM
                        and len(metadata) == len(vectors)
                    ):
                        self.vectors = self._normalize_rows(vectors)
                        self.metadata = metadata
                        print("[INFO] Vector store loaded from pickle.")
                        print(f"[INFO] Loaded {len(self.vectors)} vectors.")
                        return

                    print("[WARNING] Pickle store invalid or mismatched; falling back to processed files.")
            except Exception as e:
                print(f"[WARNING] Failed to load pickle store: {e}")

        # 2) Processed embeddings + metadata
        embeddings_path = os.path.join(PROCESSED_DATA_DIR, "embeddings.npy")
        metadata_json_path = os.path.join(PROCESSED_DATA_DIR, "metadata.json")

        if os.path.exists(embeddings_path) and os.path.exists(metadata_json_path):
            try:
                vectors = np.load(embeddings_path).astype(np.float32)
                metadata_obj = self._load_json_file(metadata_json_path)

                if isinstance(metadata_obj, dict) and "metadata" in metadata_obj:
                    metadata_obj = metadata_obj["metadata"]

                if not isinstance(metadata_obj, list):
                    raise ValueError("metadata.json must contain a list of metadata items.")

                if vectors.ndim != 2 or vectors.shape[1] != EMBEDDING_DIM:
                    raise ValueError("embeddings.npy has invalid shape.")

                if len(metadata_obj) != len(vectors):
                    raise ValueError("embeddings.npy and metadata.json length mismatch.")

                self.vectors = self._normalize_rows(vectors)
                self.metadata = metadata_obj

                print("[INFO] Vector store loaded from processed embeddings.")
                print(f"[INFO] Loaded {len(self.vectors)} vectors.")
                return

            except Exception as e:
                print(f"[WARNING] Failed to load processed embeddings: {e}")

        # 3) Empty store
        self.vectors = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        self.metadata = []
        print("[WARNING] No vector store found. Using empty in-memory store.")

    # =====================================================
    # TOTAL VECTORS
    # =====================================================

    def total_vectors(self):
        return len(self.vectors)


if __name__ == "__main__":
    manager = FAISSManager()

    dummy_vectors = np.random.rand(5, EMBEDDING_DIM).astype(np.float32)
    dummy_metadata = [{"title": f"Sample {i}"} for i in range(5)]

    manager.add_vectors(dummy_vectors, dummy_metadata)
    print("\nTotal vectors:", manager.total_vectors())

    query = np.random.rand(EMBEDDING_DIM).astype(np.float32)
    results = manager.search(query, top_k=2)

    print("\nSearch Results:\n")
    for r in results:
        print(r)

    manager.save()