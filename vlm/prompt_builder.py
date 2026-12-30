"""Two prompts. The only difference between them is the reference notes."""


class PromptBuilder:
    @staticmethod
    def _task(question: str) -> str:
        return (
            f"Question: {question}\n"
            "Name the cultural tradition shown and mention one thing in the image that supports it. "
            "Answer in one or two complete sentences."
        )

    def build_baseline_prompt(self, question: str) -> str:
        return self._task(question)

    def build_rag_prompt(self, question: str, reference_notes: str) -> str:
        return (
            "Reference notes about traditions that may be shown:\n\n"
            f"{reference_notes}\n\n"
            "Compare the image with the notes. If one of them fits, use its name exactly as written. "
            "If none fits, ignore the notes.\n\n"
            + self._task(question)
        )
