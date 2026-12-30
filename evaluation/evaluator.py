import re
import unicodedata
from collections import Counter
from typing import Dict, List, Optional, Any


class CulturalEvaluator:
    """
    Cultural entity evaluation using Precision, Recall, F1-score, and ROUGE F1.

    Features:
    - Evaluates baseline and RAG predictions against manually supplied labels.
    - Supports multiple expected entities and approved aliases.
    - Reports per-answer metrics and aggregate dataset metrics.
    - Supports micro and macro entity Precision, Recall, and F1-score.
    - Supports ROUGE-1, ROUGE-2, and ROUGE-L F1 for answer-text overlap.

    Annotation convention:
    - expected_entity / expected_entities / expected_aliases are ground-truth
      cultural entity labels.
    - reference_answer is a manually written reference answer used for ROUGE.
      ROUGE is not calculated when reference_answer is absent.
    """

    def __init__(self):
        print("[INFO] CulturalEvaluator initialized.")

    @staticmethod
    def _normalize(text: str) -> str:
        """Normalize text for entity matching."""
        text = unicodedata.normalize("NFKD", text or "")
        text = "".join(c for c in text if not unicodedata.combining(c)).strip().lower()
        text = re.sub(r"[_-]+", " ", text)
        text = re.sub(r"[^a-z0-9\s']", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _clean_list(values) -> List[str]:
        """Convert strings or lists into a clean list of strings."""
        if values is None:
            return []
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, (list, tuple, set)):
            values = [values]
        return [
            str(value).strip()
            for value in values
            if value is not None and str(value).strip()
        ]

    def _extract_expected_entities(
        self,
        expected_entity: Optional[str] = None,
        expected_aliases: Optional[List[str]] = None,
    ) -> List[str]:
        """Extract manually provided reference entities and aliases."""
        candidates = self._clean_list(expected_entity)
        candidates.extend(self._clean_list(expected_aliases))

        unique = []
        seen = set()
        for candidate in candidates:
            normalized = self._normalize(candidate)
            if normalized and normalized not in seen:
                seen.add(normalized)
                unique.append(normalized)
        return unique

    @staticmethod
    def _contains_entity(answer: str, entity: str) -> bool:
        """Match a complete phrase, not an arbitrary substring."""
        answer = CulturalEvaluator._normalize(answer)
        entity = CulturalEvaluator._normalize(entity)
        if not answer or not entity:
            return False

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(entity)
            + r"(?![a-z0-9])"
        )
        return re.search(pattern, answer) is not None

    def _predict_entities(
        self,
        answer: str,
        entity_candidates: List[str],
    ) -> List[str]:
        """Detect supplied reference entities mentioned in the answer."""
        return [
            entity for entity in entity_candidates
            if self._contains_entity(answer, entity)
        ]

    @staticmethod
    def _calculate_prf(
        true_positive: int,
        false_positive: int,
        false_negative: int,
    ) -> Dict[str, Any]:
        """Calculate entity Precision, Recall, and F1-score."""
        precision_denominator = true_positive + false_positive
        recall_denominator = true_positive + false_negative

        precision = (
            true_positive / precision_denominator
            if precision_denominator else 0.0
        )
        recall = (
            true_positive / recall_denominator
            if recall_denominator else 0.0
        )
        f1_score = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        return {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1_score, 4),
        }

    @staticmethod
    def _tokenize_for_rouge(text: str) -> List[str]:
        """
        Tokenize text for ROUGE calculations.
        Lowercases text and extracts alphanumeric word tokens.
        """
        return re.findall(r"[a-z0-9]+", (text or "").lower())

    @staticmethod
    def _rouge_n_f1(
        candidate_tokens: List[str],
        reference_tokens: List[str],
        n: int,
    ) -> Optional[float]:
        """
        Calculate ROUGE-N F1 using n-gram overlap.
        Returns None if the reference answer is empty.
        """
        if not reference_tokens:
            return None

        candidate_ngrams = Counter(
            tuple(candidate_tokens[i:i + n])
            for i in range(max(0, len(candidate_tokens) - n + 1))
        )
        reference_ngrams = Counter(
            tuple(reference_tokens[i:i + n])
            for i in range(max(0, len(reference_tokens) - n + 1))
        )

        overlap = sum((candidate_ngrams & reference_ngrams).values())
        candidate_count = sum(candidate_ngrams.values())
        reference_count = sum(reference_ngrams.values())

        precision = overlap / candidate_count if candidate_count else 0.0
        recall = overlap / reference_count if reference_count else 0.0

        if precision + recall == 0:
            return 0.0
        return round(2 * precision * recall / (precision + recall), 4)

    @staticmethod
    def _lcs_length(tokens_a: List[str], tokens_b: List[str]) -> int:
        """Return the length of the longest common subsequence."""
        # Dynamic programming with O(min(len(a), len(b))) memory.
        if len(tokens_a) < len(tokens_b):
            shorter, longer = tokens_a, tokens_b
        else:
            shorter, longer = tokens_b, tokens_a

        previous = [0] * (len(shorter) + 1)
        for token_long in longer:
            current = [0] * (len(shorter) + 1)
            for j, token_short in enumerate(shorter, start=1):
                if token_long == token_short:
                    current[j] = previous[j - 1] + 1
                else:
                    current[j] = max(previous[j], current[j - 1])
            previous = current
        return previous[-1]

    @classmethod
    def _rouge_l_f1(
        cls,
        candidate_tokens: List[str],
        reference_tokens: List[str],
    ) -> Optional[float]:
        """Calculate ROUGE-L F1 using longest-common-subsequence overlap."""
        if not reference_tokens:
            return None

        lcs = cls._lcs_length(candidate_tokens, reference_tokens)
        precision = lcs / len(candidate_tokens) if candidate_tokens else 0.0
        recall = lcs / len(reference_tokens) if reference_tokens else 0.0

        if precision + recall == 0:
            return 0.0
        return round(2 * precision * recall / (precision + recall), 4)

    @classmethod
    def calculate_rouge(
        cls,
        answer: str,
        reference_answer: Optional[str],
    ) -> Dict[str, Optional[float]]:
        """
        Calculate ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.

        ROUGE compares generated answer text with a manually written reference
        answer. It is different from entity-level Precision/Recall/F1.
        """
        if not reference_answer or not reference_answer.strip():
            return {
                "rouge1_f1": None,
                "rouge2_f1": None,
                "rougeL_f1": None,
            }

        candidate_tokens = cls._tokenize_for_rouge(answer)
        reference_tokens = cls._tokenize_for_rouge(reference_answer)

        if not reference_tokens:
            return {
                "rouge1_f1": None,
                "rouge2_f1": None,
                "rougeL_f1": None,
            }

        return {
            "rouge1_f1": cls._rouge_n_f1(
                candidate_tokens, reference_tokens, 1
            ),
            "rouge2_f1": cls._rouge_n_f1(
                candidate_tokens, reference_tokens, 2
            ),
            "rougeL_f1": cls._rouge_l_f1(
                candidate_tokens, reference_tokens
            ),
        }

    def score_response(
        self,
        answer: str,
        expected_entity: Optional[str] = None,
        expected_aliases: Optional[List[str]] = None,
        expected_entities: Optional[List[str]] = None,
        reference_answer: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a single answer.

        expected_entities:
            Distinct ground-truth entities for this sample.

        expected_entity and expected_aliases:
            Interface for one entity with approved aliases.

        reference_answer:
            Human-written reference answer for ROUGE scoring.

        Entity metrics measure whether the expected cultural entity is
        identified. ROUGE measures lexical/sequence overlap with the reference
        answer; it does not by itself prove factual correctness.
        """
        answer = answer or ""

        if expected_entities is not None:
            references = self._clean_list(expected_entities)
        else:
            references = self._clean_list(expected_entity)

        aliases = self._clean_list(expected_aliases)
        if not references and aliases:
            references = [aliases[0]]

        # For one expected entity, aliases are alternative names for the same
        # entity, not additional distinct ground-truth entities.
        if len(references) == 1:
            reference_aliases = references + aliases
        else:
            reference_aliases = references

        rouge_scores = self.calculate_rouge(answer, reference_answer)

        # No entity labels: return unavailable entity metrics, but still
        # calculate ROUGE if a reference answer was provided.
        if not reference_aliases:
            return {
                "labels_provided": False,
                "true_positive": None,
                "false_positive": None,
                "false_negative": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "predicted_entities": [],
                "expected_entities": [],
                **rouge_scores,
            }

        if len(references) == 1:
            matched = any(
                self._contains_entity(answer, alias)
                for alias in reference_aliases
            )
            tp = int(matched)
            fp = int(not matched and bool(answer.strip()))
            fn = int(not matched)
            scores = self._calculate_prf(tp, fp, fn)

            return {
                "labels_provided": True,
                **scores,
                "predicted_entities": [references[0]] if matched else [],
                "expected_entities": references,
                **rouge_scores,
            }

        # Multi-entity scoring against the supplied ground-truth vocabulary.
        predicted = [
            entity for entity in references
            if self._contains_entity(answer, entity)
        ]
        predicted_set = set(predicted)
        reference_set = set(references)

        tp = len(predicted_set & reference_set)
        fp = len(predicted_set - reference_set)
        fn = len(reference_set - predicted_set)

        return {
            "labels_provided": True,
            **self._calculate_prf(tp, fp, fn),
            "predicted_entities": predicted,
            "expected_entities": references,
            **rouge_scores,
        }

    def evaluate(self, results: dict) -> dict:
        """Compare baseline and RAG answers using the same labels/reference."""
        baseline_answer = results.get("baseline_answer", "")
        rag_answer = results.get("rag_answer", "")

        expected_entity = results.get("expected_entity")
        expected_aliases = results.get("expected_aliases")
        expected_entities = results.get("expected_entities")
        reference_answer = results.get("reference_answer")

        common_args = {
            "expected_entity": expected_entity,
            "expected_aliases": expected_aliases,
            "expected_entities": expected_entities,
            "reference_answer": reference_answer,
        }

        baseline_scores = self.score_response(
            answer=baseline_answer, **common_args
        )
        rag_scores = self.score_response(
            answer=rag_answer, **common_args
        )

        labels_provided = baseline_scores["labels_provided"]

        metric_names = [
            "precision", "recall", "f1_score",
            "rouge1_f1", "rouge2_f1", "rougeL_f1",
        ]
        delta = {}
        for metric in metric_names:
            baseline_value = baseline_scores[metric]
            rag_value = rag_scores[metric]
            delta[metric] = (
                round(rag_value - baseline_value, 4)
                if baseline_value is not None and rag_value is not None
                else None
            )

        return {
            "expected_entity": expected_entity,
            "expected_entities": expected_entities,
            "reference_answer": reference_answer,
            "labels_provided": labels_provided,
            "baseline_scores": baseline_scores,
            "rag_scores": rag_scores,
            "delta": delta,
            "baseline_precision": baseline_scores["precision"],
            "rag_precision": rag_scores["precision"],
            "baseline_recall": baseline_scores["recall"],
            "rag_recall": rag_scores["recall"],
            "baseline_f1_score": baseline_scores["f1_score"],
            "rag_f1_score": rag_scores["f1_score"],
            "f1_delta": delta["f1_score"],
            "baseline_rouge1_f1": baseline_scores["rouge1_f1"],
            "rag_rouge1_f1": rag_scores["rouge1_f1"],
            "baseline_rouge2_f1": baseline_scores["rouge2_f1"],
            "rag_rouge2_f1": rag_scores["rouge2_f1"],
            "baseline_rougeL_f1": baseline_scores["rougeL_f1"],
            "rag_rougeL_f1": rag_scores["rougeL_f1"],
        }

    @staticmethod
    def _aggregate_scores(
        samples: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Aggregate entity metrics:
        - Micro: pool TP, FP, FN before calculating P/R/F1.
        - Macro: average per-sample entity P/R/F1.

        ROUGE metrics are aggregated as macro averages over samples with
        available reference answers.
        """
        valid = [
            sample for sample in samples
            if sample.get("labels_provided")
        ]

        rouge_names = ["rouge1_f1", "rouge2_f1", "rougeL_f1"]
        rouge_macro = {}
        for metric in rouge_names:
            values = [
                sample[metric] for sample in samples
                if sample.get(metric) is not None
            ]
            rouge_macro[metric] = (
                round(sum(values) / len(values), 4) if values else None
            )

        if not valid:
            return {
                "sample_count": len(samples),
                "evaluated_count": 0,
                "micro": None,
                "macro": None,
                "rouge_macro": rouge_macro,
                "rouge_evaluated_count": sum(
                    1 for sample in samples
                    if any(sample.get(m) is not None for m in rouge_names)
                ),
            }

        total_tp = sum(s["true_positive"] for s in valid)
        total_fp = sum(s["false_positive"] for s in valid)
        total_fn = sum(s["false_negative"] for s in valid)

        micro = CulturalEvaluator._calculate_prf(
            total_tp, total_fp, total_fn
        )

        macro = {
            metric: round(
                sum(s[metric] for s in valid) / len(valid), 4
            )
            for metric in ["precision", "recall", "f1_score"]
        }

        return {
            "sample_count": len(samples),
            "evaluated_count": len(valid),
            "micro": micro,
            "macro": macro,
            "rouge_macro": rouge_macro,
            "rouge_evaluated_count": sum(
                1 for sample in samples
                if any(sample.get(m) is not None for m in rouge_names)
            ),
        }

    def evaluate_dataset(self, dataset: List[dict]) -> dict:
        """Evaluate a dataset and return per-sample and aggregate metrics."""
        baseline_results = []
        rag_results = []
        comparisons = []

        for index, item in enumerate(dataset):
            evaluation = self.evaluate(item)
            baseline_results.append(evaluation["baseline_scores"])
            rag_results.append(evaluation["rag_scores"])
            comparisons.append({
                "sample_id": item.get("id", index),
                "evaluation": evaluation,
            })

        baseline_aggregate = self._aggregate_scores(baseline_results)
        rag_aggregate = self._aggregate_scores(rag_results)

        aggregate_delta = {}
        for average_type in ["micro", "macro", "rouge_macro"]:
            baseline_metrics = baseline_aggregate[average_type]
            rag_metrics = rag_aggregate[average_type]

            if baseline_metrics is None or rag_metrics is None:
                aggregate_delta[average_type] = None
                continue

            aggregate_delta[average_type] = {}
            for metric, rag_value in rag_metrics.items():
                baseline_value = baseline_metrics.get(metric)
                aggregate_delta[average_type][metric] = (
                    round(rag_value - baseline_value, 4)
                    if baseline_value is not None and rag_value is not None
                    else None
                )

        return {
            "baseline": baseline_aggregate,
            "rag": rag_aggregate,
            "delta": aggregate_delta,
            "comparisons": comparisons,
        }

    @staticmethod
    def format_summary(evaluation: dict) -> str:
        """Format a readable per-sample evaluation summary."""
        lines = [
            "CULTURAL ENTITY AND ROUGE EVALUATION SUMMARY",
            "=" * 72,
        ]

        baseline = evaluation["baseline_scores"]
        rag = evaluation["rag_scores"]
        delta = evaluation["delta"]

        if not evaluation.get("labels_provided"):
            lines.append(
                "Entity metrics unavailable: no manual reference entity labels."
            )
        else:
            lines.extend([
                "",
                f"{'Metric':<18} {'Baseline':>12} {'RAG':>12} {'Delta':>12}",
                "-" * 58,
            ])
            for metric, label in [
                ("precision", "Entity Precision"),
                ("recall", "Entity Recall"),
                ("f1_score", "Entity F1"),
                ("rouge1_f1", "ROUGE-1 F1"),
                ("rouge2_f1", "ROUGE-2 F1"),
                ("rougeL_f1", "ROUGE-L F1"),
            ]:
                b = baseline.get(metric)
                r = rag.get(metric)
                d = delta.get(metric)
                lines.append(
                    f"{label:<18} "
                    f"{b if b is not None else 'N/A':>12} "
                    f"{r if r is not None else 'N/A':>12} "
                    f"{d if d is not None else 'N/A':>12}"
                )

        if not evaluation.get("reference_answer"):
            lines.extend([
                "",
                "ROUGE unavailable: add a manually written 'reference_answer' "
                "to this sample.",
            ])
        else:
            lines.extend([
                "",
                f"Reference answer: {evaluation['reference_answer']}",
            ])

        lines.extend([
            f"Expected entity/entities: "
            f"{evaluation.get('expected_entities') or evaluation.get('expected_entity')}",
            f"Baseline predictions: {baseline['predicted_entities']}",
            f"RAG predictions:      {rag['predicted_entities']}",
        ])
        return "\n".join(lines)


if __name__ == "__main__":
    print("===== TESTING CulturalEvaluator =====")
    evaluator = CulturalEvaluator()

    # IMPORTANT:
    # reference_answer must be a manually written ideal/reference answer.
    # It is used for ROUGE. expected_entity/aliases are used for entity scores.
    example = {
        "id": "sample_001",
        "image": "holi.jpg",
        "question": "What does this festival symbolize?",
        "retrieved_context": (
            "Holi is a Hindu festival known as the festival of colors."
        ),
        "baseline_answer": "The image shows a celebration.",
        "rag_answer": (
            "Holi is a Hindu festival associated with colors, joy, and renewal."
        ),
        "expected_entity": "Holi",
        "expected_aliases": ["Festival of Colors"],
        "reference_answer": (
            "Holi is a Hindu festival known as the festival of colors "
            "that celebrates joy and the arrival of spring."
        ),
    }

    result = evaluator.evaluate(example)
    print(evaluator.format_summary(result))

    # Dataset-level evaluation. Add reference_answer to every item for ROUGE.
    dataset = [
        example,
        {
            "id": "sample_002",
            "baseline_answer": "This is Diwali.",
            "rag_answer": (
                "Diwali is a festival of lights celebrated by many communities "
                "in India."
            ),
            "expected_entity": "Diwali",
            "expected_aliases": ["Deepavali"],
            "reference_answer": (
                "Diwali, also called Deepavali, is a festival of lights "
                "celebrated by many communities in India."
            ),
        },
        {
            "id": "sample_003",
            "baseline_answer": "This may be a cultural ceremony.",
            "rag_answer": (
                "This is a traditional tea ceremony in Japan."
            ),
            "expected_entity": "Japanese tea ceremony",
            "expected_aliases": ["tea ceremony"],
            "reference_answer": (
                "The Japanese tea ceremony is a traditional practice in Japan "
                "centered on preparing and serving tea."
            ),
        },
    ]

    dataset_results = evaluator.evaluate_dataset(dataset)

    print("\n===== DATASET-LEVEL RESULTS =====")
    print("\nBaseline aggregate:")
    print(dataset_results["baseline"])
    print("\nRAG aggregate:")
    print(dataset_results["rag"])
    print("\nRAG improvement:")
    print(dataset_results["delta"])

    print("\n===== PER-SAMPLE COMPARISONS =====")
    for comparison in dataset_results["comparisons"]:
        print(f"\nSample: {comparison['sample_id']}")
        print(evaluator.format_summary(comparison["evaluation"]))

    print("\n===== TEST COMPLETE =====")
