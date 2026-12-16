import torch
import numpy as np

from PIL import Image
from transformers import CLIPProcessor, CLIPModel

from utils.config import (
    CLIP_MODEL_NAME,
    EMBEDDER_DEVICE,
)


class CLIPEmbedder:
    """
    CLIP embedding system for:
    - text
    - image
    - multimodal retrieval

    Strict image-first policy:
    - if an image is provided, use the image embedding directly
    - if image embedding fails, raise an error instead of silently falling back
      to text-only retrieval
    - do not expand retrieval queries with cultural keywords
    """

    def __init__(self):
        print("[INFO] Loading CLIP model...")

        self.device = EMBEDDER_DEVICE
        dtype = torch.float32 if self.device == "cpu" else torch.float16

        self.model = CLIPModel.from_pretrained(
            CLIP_MODEL_NAME,
            torch_dtype=dtype
        ).to(self.device)

        self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
        self.model.eval()

        print("[INFO] CLIP model loaded successfully.")

    @staticmethod
    def normalize_embedding(embedding):
        if len(embedding.shape) == 1:
            norm = np.linalg.norm(embedding)
            if norm == 0:
                return embedding
            return embedding / norm

        norm = np.linalg.norm(embedding, axis=-1, keepdims=True)
        norm[norm == 0] = 1e-8
        return embedding / norm

    def _to_device(self, batch):
        return {k: v.to(self.device) for k, v in batch.items()}

    def embed_text(self, text):
        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        inputs = self._to_device(inputs)

        with torch.inference_mode():
            text_features = self.model.get_text_features(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            )

        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features[0].cpu().numpy()

    def embed_image(self, image_path):
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Failed to open image '{image_path}': {e}") from e

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )
        inputs = self._to_device(inputs)

        with torch.inference_mode():
            image_features = self.model.get_image_features(
                pixel_values=inputs["pixel_values"]
            )

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return image_features[0].cpu().numpy()

    def enhance_cultural_query(self, question):
        """
        Kept only for compatibility.
        No query expansion is applied, so retrieval stays image-first.
        """
        return (question or "").strip()

    def embed_multimodal_query(
        self,
        question,
        image_path=None,
        alpha=None,
        text_weight=None,
        image_weight=None
    ):
        """
        Strict image-first retrieval.

        If an image is available:
        - use image embedding directly

        If image embedding fails or no image is provided:
        - raise an error
        - do not fall back to text-only retrieval
        - do not expand the question with cultural keywords
        """
        if image_path is None:
            raise ValueError(
                "image_path is required for retrieval. "
                "This project uses strict image-first retrieval."
            )

        try:
            image_embedding = self.embed_image(image_path)
            return self.normalize_embedding(image_embedding)
        except Exception as e:
            raise RuntimeError(
                f"Image embedding failed for '{image_path}'. "
                f"Strict image-first retrieval does not fall back to text. "
                f"Original error: {e}"
            ) from e

    def embed_text_batch(self, texts):
        inputs = self.processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        inputs = self._to_device(inputs)

        with torch.inference_mode():
            text_features = self.model.get_text_features(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            )

        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().numpy()