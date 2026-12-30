"""Baseline LLaVA and retrieval-augmented LLaVA, run under identical settings."""
import gc
import os
from typing import Any, Dict

import torch

from retrieval.confidence import entries_for_prompt, retrieval_confidence
from retrieval.retriever import CulturalRetriever
from vlm.llava_inference import LLaVAInference
from vlm.prompt_builder import PromptBuilder

GENERATION_TOKENS = 96
BASELINE_GENERATION_TOKENS = GENERATION_TOKENS
RAG_GENERATION_TOKENS = GENERATION_TOKENS
# Used for BOTH approaches, so any difference comes from the reference notes.
GENERATION_SETTINGS = dict(
    max_new_tokens=GENERATION_TOKENS, min_new_tokens=12, temperature=0.0,
    do_sample=False, top_p=1.0, repetition_penalty=1.02,
)


class CultureAwareRAGSystem:
    def __init__(self, llava_agent=None):
        self.llava_agent = llava_agent if llava_agent is not None else LLaVAInference()
        self.retriever = CulturalRetriever()
        self.prompt_builder = PromptBuilder()

    def _generate(self, image_path: str, prompt: str) -> Dict[str, Any]:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        raw = self.llava_agent.generate(image_path=image_path, prompt=prompt, **GENERATION_SETTINGS)
        return {"prompt": prompt, "raw_response": raw, "response": self.llava_agent.clean_response(raw)}

    def generate_baseline_answer(self, image_path: str, question: str) -> Dict[str, Any]:
        result = self._generate(image_path, self.prompt_builder.build_baseline_prompt(question))
        result["question"] = question
        return result

    def generate_rag_answer(self, image_path: str, question: str, top_k: int = 3) -> Dict[str, Any]:
        # at least 2 results are needed to measure the gap, at least 3 for the low-confidence prompt
        results = self.retriever.retrieve(image_path, top_k=max(3, top_k))
        notes = self.retriever.build_context(entries_for_prompt(results))
        prompt = (self.prompt_builder.build_rag_prompt(question, notes) if notes
                  else self.prompt_builder.build_baseline_prompt(question))
        result = self._generate(image_path, prompt)
        result.update(
            question=question,
            retrieved_results=results[: max(3, top_k)],
            retrieved_context=notes,
            retrieval_confidence=retrieval_confidence(results),
            top_candidate=results[0] if results else None,
        )
        return result

    def compare_baseline_vs_rag(self, image_path: str, question: str, top_k: int = 3) -> Dict[str, Any]:
        baseline = self.generate_baseline_answer(image_path, question)
        self._clear_cache()
        rag = self.generate_rag_answer(image_path, question, top_k=top_k)
        self._clear_cache()
        return {"baseline": baseline, "rag": rag}

    def process_query(self, query: str, image_path: str = None) -> str:
        if image_path is None:
            raise ValueError("process_query requires image_path.")
        return self.generate_rag_answer(image_path, query)["response"]

    @staticmethod
    def _clear_cache():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
