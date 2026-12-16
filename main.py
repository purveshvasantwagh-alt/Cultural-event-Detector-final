import gc
import os
import re
from typing import Any, Dict, List, Optional

import torch

from retrieval.retriever import CulturalRetriever
from utils.config import (
    BASELINE_MAX_NEW_TOKENS,
    MAX_RETRIEVAL_CONTEXT_CHARS,
    MAX_RETRIEVAL_CONTEXT_ITEMS,
    RAG_MAX_NEW_TOKENS,
)
from vlm.llava_inference import LLaVAInference
from vlm.prompt_builder import PromptBuilder


GENERATION_TOKENS = 96  # same budget for baseline and RAG
BASELINE_GENERATION_TOKENS = GENERATION_TOKENS
RAG_GENERATION_TOKENS = GENERATION_TOKENS
RAG_REPAIR_TOKENS = max(RAG_GENERATION_TOKENS + 24, 120)

# Conservative, but not so strict that obvious matches get suppressed.
HIGH_CONFIDENCE_SIMILARITY = 0.78
MEDIUM_CONFIDENCE_SIMILARITY = 0.66
HIGH_CONFIDENCE_GAP = 0.08
MEDIUM_CONFIDENCE_GAP = 0.04


class CultureAwareRAGSystem:
    """
    Culture-aware multimodal RAG system.
    """

    GENERIC_MARKERS = (
        "cannot determine",
        "can't determine",
        "not enough information",
        "hard to say",
        "unclear",
        "ambiguous",
        "no specific tradition",
        "no cultural tradition",
        "no tradition visible",
        "various cultural traditions",
        "group of people",
        "people dancing",
        "traditional clothing",
        "could be",
        "might be",
        "appears to be",
        "seems to be",
        "insufficient info",
        "same as baseline",
        "same as above",
    )

    REFUSAL_MARKERS = (
        "none",
        "no cultural",
        "cannot determine",
        "can't determine",
        "not enough information",
        "not possible to determine",
        "hard to say",
        "insufficient info",
        "same as baseline",
        "same as above",
    )

    HIGH_RISK_TITLE_TERMS = (
        "coffee",
        "sharing",
        "festival",
        "ritual",
        "ceremony",
        "dance",
        "mask",
        "cloth",
        "dress",
        "bread",
        "beadwork",
        "dervishes",
        "haka",
        "inukshuk",
        "yakshagana",
        "yoruba",
        "hanbok",
        "qipao",
        "prayer flags",
        "pysanka",
        "pho",
        "kente",
        "carnival",
        "day of the dead",
        "turkish coffee",
        "lavash",
        "mate",
        "sema",
    )

    # Safety/repair-only conflict hints.
    # These are not used for retrieval.
    REPAIR_CONFLICT_TERMS = {
        "kimono": (
            "chinese dress",
            "korean dress",
            "hanbok",
            "qipao",
            "cheongsam",
            "traditional chinese",
            "traditional korean",
        ),
        "hanbok": (
            "chinese dress",
            "japanese dress",
            "kimono",
            "qipao",
            "cheongsam",
            "traditional chinese",
        ),
        "qipao": (
            "japanese dress",
            "korean dress",
            "kimono",
            "hanbok",
            "cheongsam",
        ),
        "whirling dervishes": (
            "belly dancer",
            "belly dancers",
            "belly dancing",
            "generic dance",
            "flamenco",
        ),
        "sema ceremony": (
            "belly dancer",
            "belly dancers",
            "belly dancing",
            "generic dance",
            "flamenco",
        ),
        "yoruba festival": (
            "maasai",
            "kente",
            "ashanti",
            "generic african",
            "african dress",
            "african clothing",
        ),
        "aso oke": (
            "maasai",
            "kente",
            "generic african",
            "african dress",
            "african clothing",
        ),
        "kente cloth": (
            "aso oke",
            "maasai",
            "generic african",
            "african print",
        ),
        "carnival in brazil": (
            "day of the dead",
            "obon festival",
            "generic parade float",
        ),
        "day of the dead": (
            "carnival in brazil",
            "obon festival",
            "generic parade float",
        ),
    }

    def __init__(
        self,
        llava_agent: Optional[Any] = None,
        config_path: str = "configs/config.py"
    ):
        print("[INFO] Initializing CultureAwareRAGSystem...")

        self.config_path = config_path
        self.llava_agent = llava_agent if llava_agent is not None else LLaVAInference()
        self.retriever = CulturalRetriever()
        self.prompt_builder = PromptBuilder()

        print("[INFO] CultureAwareRAGSystem initialized successfully.")

    @staticmethod
    def _normalize(text: str) -> str:
        return (text or "").strip().lower()

    @staticmethod
    def _clean_list(values) -> List[str]:
        if not values:
            return []
        if isinstance(values, list):
            return [str(v).strip() for v in values if str(v).strip()]
        if isinstance(values, str):
            v = values.strip()
            return [v] if v else []
        return [str(values).strip()]

    def _candidate_phrases(self, top_candidate) -> List[str]:
        if not top_candidate:
            return []

        phrases: List[str] = []

        title = str(top_candidate.get("title", "") or "").strip()
        if title:
            phrases.append(title.lower())

        aliases = self._clean_list(top_candidate.get("entity_aliases"))
        for alias in aliases:
            alias_s = str(alias).strip()
            if alias_s:
                phrases.append(alias_s.lower())

        country = str(top_candidate.get("country", "") or "").strip()
        culture = str(top_candidate.get("culture", "") or "").strip()
        facet = str(top_candidate.get("facet", "") or "").strip()
        region = str(top_candidate.get("region", "") or "").strip()

        if country:
            phrases.append(country.lower())
        if culture:
            phrases.append(culture.lower())
        if facet:
            phrases.append(facet.lower())
        if region:
            phrases.append(region.lower())

        return phrases

    def _response_mentions_candidate(self, text: str, top_candidate) -> bool:
        text_l = (text or "").lower()
        for phrase in self._candidate_phrases(top_candidate):
            if phrase and phrase in text_l:
                return True
        return False

    def _response_shows_conflict(self, text: str, top_candidate) -> bool:
        if not top_candidate:
            return False

        title = self._normalize(str(top_candidate.get("title", "") or ""))
        conflict_terms = self.REPAIR_CONFLICT_TERMS.get(title, ())
        text_l = (text or "").lower()
        return any(term in text_l for term in conflict_terms)

    def _generate_raw_response(
        self,
        image_path: str,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        min_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        do_sample: Optional[bool] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
    ) -> str:
        generation_kwargs: Dict[str, Any] = {
            "image_path": image_path,
            "prompt": prompt,
        }

        if max_new_tokens is not None:
            generation_kwargs["max_new_tokens"] = max_new_tokens
        if min_new_tokens is not None:
            generation_kwargs["min_new_tokens"] = min_new_tokens
        if temperature is not None:
            generation_kwargs["temperature"] = temperature
        if do_sample is not None:
            generation_kwargs["do_sample"] = do_sample
        if top_p is not None:
            generation_kwargs["top_p"] = top_p
        if repetition_penalty is not None:
            generation_kwargs["repetition_penalty"] = repetition_penalty

        if hasattr(self.llava_agent, "generate"):
            try:
                return self.llava_agent.generate(**generation_kwargs)
            except TypeError:
                return self.llava_agent.generate(image_path, prompt)

        if hasattr(self.llava_agent, "generate_response"):
            try:
                return self.llava_agent.generate_response(**generation_kwargs)
            except TypeError:
                return self.llava_agent.generate_response(prompt, image_path)

        raise AttributeError(
            "llava_agent must provide either `generate(image_path=..., prompt=...)` or `generate_response(...)`."
        )

    def _clean_response(self, response: str) -> str:
        cleaner = getattr(self.llava_agent, "clean_response", None)
        if callable(cleaner):
            return cleaner(response)
        return (response or "").strip()

    def _clear_runtime_cache(self):
        if hasattr(self.llava_agent, "clear_cuda_cache"):
            try:
                self.llava_agent.clear_cuda_cache()
            except Exception:
                pass

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
        gc.collect()

    def _truncate_context(self, context: str) -> str:
        context = (context or "").strip()
        if len(context) <= MAX_RETRIEVAL_CONTEXT_CHARS:
            return context
        return context[: MAX_RETRIEVAL_CONTEXT_CHARS - 3].rstrip() + "..."

    @staticmethod
    def _word_count(text: str) -> int:
        return len((text or "").strip().split())

    @staticmethod
    def _contains_any(text: str, phrases) -> bool:
        text_l = (text or "").lower()
        return any(phrase in text_l for phrase in phrases)

    def _top_similarity(self, retrieved_results) -> float:
        if not retrieved_results:
            return 0.0
        return float(retrieved_results[0].get("similarity_score", 0.0) or 0.0)

    def _is_high_risk_candidate(self, top_candidate) -> bool:
        if not top_candidate:
            return False

        title = self._normalize(str(top_candidate.get("title", "") or ""))
        if not title:
            return False

        return any(term in title for term in self.HIGH_RISK_TITLE_TERMS)

    def _response_needs_repair(
        self,
        response: str,
        top_candidate=None,
        top_similarity: float = 0.0
    ) -> bool:
        text = (response or "").strip()
        text_l = text.lower()

        if not text:
            return True

        if len(text) < 24:
            return True

        if self._word_count(text) < 5:
            return True

        if text.endswith(("...", "-", "—", ":", ";", ",")):
            return True

        if not re.search(r"[.!?]$", text):
            return True

        if "question (revised)" in text_l or "answer:" in text_l or "response:" in text_l:
            return True

        if any(text_l.startswith(marker) for marker in self.REFUSAL_MARKERS):
            return True

        if self._contains_any(text, ("same as baseline", "same as above")):
            return True

        if top_candidate is not None:
            # If the answer explicitly drifts into a known wrong label, repair it.
            if self._response_shows_conflict(text, top_candidate):
                return True

            # For exact-match high-risk items, a generic answer is not good enough.
            if self._is_high_risk_candidate(top_candidate) and top_similarity >= HIGH_CONFIDENCE_SIMILARITY:
                if not self._response_mentions_candidate(text, top_candidate):
                    if self._contains_any(text, self.GENERIC_MARKERS):
                        return True

        return False

    def _infer_retrieval_confidence(self, retrieved_results) -> str:
        """
        Confidence is based only on retrieval scores, not question text.
        """
        if not retrieved_results:
            return "low"

        top_candidate = retrieved_results[0]
        top_similarity = float(top_candidate.get("similarity_score", 0.0) or 0.0)

        second_similarity = 0.0
        if len(retrieved_results) > 1:
            second_similarity = float(retrieved_results[1].get("similarity_score", 0.0) or 0.0)

        similarity_gap = top_similarity - second_similarity

        if top_similarity >= HIGH_CONFIDENCE_SIMILARITY and similarity_gap >= HIGH_CONFIDENCE_GAP:
            return "high"

        if top_similarity >= MEDIUM_CONFIDENCE_SIMILARITY or similarity_gap >= MEDIUM_CONFIDENCE_GAP:
            return "medium"

        return "low"

    def _build_prompt_context(self, retrieved_results, retrieval_confidence: str) -> str:
        if not retrieved_results:
            return "No relevant cultural context found."

        items = retrieved_results[:1]
        return self._truncate_context(self.retriever.build_context(items))

    def _repair_rag_answer(
        self,
        image_path: str,
        question: str,
        prompt_context: str,
        top_candidate: Optional[Dict[str, Any]],
        top_similarity: float,
        max_new_tokens: int,
        raw_response: str,
        cleaned_response: str,
        retrieval_confidence: str,
    ):
        if not top_candidate:
            return raw_response, cleaned_response

        # Repair if the answer is weak, generic, or confidently wrong.
        if not self._response_needs_repair(
            cleaned_response,
            top_candidate=top_candidate,
            top_similarity=top_similarity
        ):
            return raw_response, cleaned_response

        # High/medium confidence is enough to justify a repair attempt for exact-match
        # high-risk entries.
        if retrieval_confidence == "low" and not self._is_high_risk_candidate(top_candidate):
            return raw_response, cleaned_response

        repair_prompt = self.prompt_builder.build_entity_repair_prompt(
            question=question,
            retrieved_context=prompt_context,
            target_title=top_candidate.get("title"),
            target_country=top_candidate.get("country"),
            target_facet=top_candidate.get("facet"),
            target_aliases=top_candidate.get("entity_aliases"),
        )

        repair_raw = self._generate_raw_response(
            image_path=image_path,
            prompt=repair_prompt,
            max_new_tokens=max(RAG_REPAIR_TOKENS, max_new_tokens + 24),
            min_new_tokens=24,
            temperature=0.0,
            do_sample=False,
            top_p=1.0,
            repetition_penalty=1.02,
        )
        repair_cleaned = self._clean_response(repair_raw)

        if self._response_needs_repair(
            repair_cleaned,
            top_candidate=top_candidate,
            top_similarity=top_similarity
        ):
            return raw_response, cleaned_response

        # Prefer the repair only if it is at least as complete as the original.
        if len(repair_cleaned) >= len(cleaned_response):
            return repair_raw, repair_cleaned

        return raw_response, cleaned_response

    def generate_baseline_answer(
        self,
        image_path: str,
        question: str,
        max_new_tokens: int = BASELINE_GENERATION_TOKENS
    ) -> Dict[str, Any]:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        prompt = self.prompt_builder.build_baseline_prompt(question)

        raw_response = self._generate_raw_response(
            image_path=image_path,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            min_new_tokens=12,
            temperature=0.0,
            do_sample=False,
            top_p=1.0,
            repetition_penalty=1.02,
        )

        cleaned_response = self._clean_response(raw_response)

        return {
            "question": question,
            "prompt": prompt,
            "raw_response": raw_response,
            "response": cleaned_response,
        }

    def generate_rag_answer(
        self,
        image_path: str,
        question: str,
        top_k: int = 3,
        max_new_tokens: int = RAG_GENERATION_TOKENS
    ) -> Dict[str, Any]:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        effective_top_k = max(1, min(top_k, MAX_RETRIEVAL_CONTEXT_ITEMS))

        retrieval_output = self.retriever.retrieve_context(
            question=question,
            image_path=image_path,
            top_k=effective_top_k,
            use_image_for_retrieval=True
        )

        retrieved_results = retrieval_output.get("retrieved_results", [])
        full_retrieved_context = self._truncate_context(retrieval_output.get("context", ""))
        top_candidate = retrieved_results[0] if retrieved_results else None
        top_similarity = self._top_similarity(retrieved_results)
        retrieval_confidence = self._infer_retrieval_confidence(retrieved_results)
        prompt_context = self._build_prompt_context(retrieved_results, retrieval_confidence)
        high_risk_candidate = bool(top_candidate and self._is_high_risk_candidate(top_candidate))

        target_title = top_candidate.get("title") if top_candidate else None
        target_country = top_candidate.get("country") if top_candidate else None
        target_facet = top_candidate.get("facet") if top_candidate else None
        target_aliases = top_candidate.get("entity_aliases") if top_candidate else None

        # High-risk exact-match candidates get the guarded prompt even if retrieval
        # confidence is only medium. That is where the remaining confusion usually happens.
        if not retrieved_results:
            prompt = self.prompt_builder.build_low_confidence_prompt(question)
        elif high_risk_candidate:
            prompt = self.prompt_builder.build_high_risk_prompt(
                question=question,
                retrieved_context=prompt_context,
                retrieval_confidence=retrieval_confidence,
                target_title=target_title,
                target_country=target_country,
                target_facet=target_facet,
                target_aliases=target_aliases,
            )
        elif retrieval_confidence == "low":
            prompt = self.prompt_builder.build_low_confidence_prompt(question)
        elif retrieval_confidence == "high":
            prompt = self.prompt_builder.build_rag_prompt(
                question=question,
                retrieved_context=prompt_context,
                retrieval_confidence=retrieval_confidence,
                target_title=target_title,
                target_country=target_country,
                target_facet=target_facet,
                target_aliases=target_aliases,
            )
        else:
            prompt = self.prompt_builder.build_cautious_rag_prompt(
                question=question,
                retrieved_context=prompt_context,
                retrieval_confidence=retrieval_confidence,
                target_title=target_title,
                target_country=target_country,
                target_facet=target_facet,
                target_aliases=target_aliases,
            )

        raw_response = self._generate_raw_response(
            image_path=image_path,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            min_new_tokens=18,
            temperature=0.0,
            do_sample=False,
            top_p=1.0,
            repetition_penalty=1.02,
        )

        cleaned_response = self._clean_response(raw_response)

        raw_response, cleaned_response = self._repair_rag_answer(
            image_path=image_path,
            question=question,
            prompt_context=prompt_context,
            top_candidate=top_candidate,
            top_similarity=top_similarity,
            max_new_tokens=max_new_tokens,
            raw_response=raw_response,
            cleaned_response=cleaned_response,
            retrieval_confidence=retrieval_confidence,
        )

        return {
            "question": question,
            "prompt": prompt,
            "raw_response": raw_response,
            "response": cleaned_response,
            "retrieved_results": retrieved_results,
            "retrieved_context": full_retrieved_context,
            "retrieval_confidence": retrieval_confidence,
            "top_candidate": top_candidate,
        }

    def compare_baseline_vs_rag(
        self,
        image_path: str,
        question: str,
        top_k: int = 3
    ) -> Dict[str, Any]:
        self._clear_runtime_cache()

        baseline_result = self.generate_baseline_answer(
            image_path=image_path,
            question=question,
            max_new_tokens=BASELINE_GENERATION_TOKENS
        )

        self._clear_runtime_cache()

        rag_result = self.generate_rag_answer(
            image_path=image_path,
            question=question,
            top_k=top_k,
            max_new_tokens=RAG_GENERATION_TOKENS
        )

        self._clear_runtime_cache()

        return {
            "baseline": baseline_result,
            "rag": rag_result,
        }

    def process_query(self, query: str, image_path: str = None):
        if image_path is None:
            raise ValueError("process_query requires image_path for this multimodal system.")

        rag_result = self.generate_rag_answer(
            image_path=image_path,
            question=query,
            top_k=3,
            max_new_tokens=RAG_GENERATION_TOKENS
        )

        return rag_result["response"]


def run_system_demo():
    print("\n========================================")
    print("LOADING CULTURE-AWARE RAG SYSTEM")
    print("========================================\n")

    torch.cuda.empty_cache()
    gc.collect()

    system = CultureAwareRAGSystem()

    dummy_image_path = "data/dummy_image.jpg"
    if not os.path.exists("data"):
        os.makedirs("data", exist_ok=True)

    if not os.path.exists(dummy_image_path):
        from PIL import Image
        img = Image.new("RGB", (60, 30), color="red")
        img.save(dummy_image_path)
        print(f"[INFO] Created dummy image at {dummy_image_path}")

    question = "What is the color of the object?"

    print("\n--- Baseline Demo ---")
    baseline = system.generate_baseline_answer(
        image_path=dummy_image_path,
        question=question
    )
    print(baseline["response"])

    print("\n--- RAG Demo ---")
    rag = system.generate_rag_answer(
        image_path=dummy_image_path,
        question=question,
        top_k=3
    )
    print(rag["response"])

    print("\n========================================")
    print("DEMO COMPLETE")
    print("========================================\n")


if __name__ == "__main__":
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    run_system_demo()