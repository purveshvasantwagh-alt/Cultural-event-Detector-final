from textwrap import dedent


class PromptBuilder:
    """
    Builds prompts for:
    - baseline VLM
    - RAG-enhanced VLM
    - cautious fallback
    - generic repair
    - high-risk disambiguation
    """

    def __init__(self):
        print("[INFO] PromptBuilder initialized.")

    @staticmethod
    def _format_aliases(target_aliases):
        if not target_aliases:
            return ""
        if isinstance(target_aliases, str):
            return target_aliases.strip()
        if isinstance(target_aliases, list):
            cleaned = [str(x).strip() for x in target_aliases if str(x).strip()]
            return ", ".join(cleaned)
        return str(target_aliases).strip()

    @staticmethod
    def _entity_instruction(
        target_title=None,
        target_country=None,
        target_facet=None,
        target_aliases=None
    ):
        parts = []
        if target_title:
            parts.append(f"exact_entity={target_title}")
        if target_country:
            parts.append(f"country={target_country}")
        if target_facet:
            parts.append(f"facet={target_facet}")

        alias_text = PromptBuilder._format_aliases(target_aliases)
        if alias_text:
            parts.append(f"aliases={alias_text}")

        return " | ".join(parts)

    def build_baseline_prompt(self, question):
        return dedent(f"""
        You are a careful vision-language assistant.

        Answer using only the image.
        If the image is ambiguous, say so briefly and describe only visible details.
        Do not force a culture, country, or tradition unless the image strongly supports it.
        Do not guess a specific label from weak evidence.
        Do not invent objects, symbols, or background details.
        Do not use "None" as an answer.

        Question:
        {question}

        Answer in one complete sentence of about 12 to 20 words.
        Use normal capitalization and end with a period:
        """).strip()

    def build_rag_prompt(
        self,
        question,
        retrieved_context,
        retrieval_confidence="high",
        target_title=None,
        target_country=None,
        target_facet=None,
        target_aliases=None
    ):
        entity_text = self._entity_instruction(
            target_title=target_title,
            target_country=target_country,
            target_facet=target_facet,
            target_aliases=target_aliases
        )

        target_block = ""
        if entity_text:
            target_block = f"Best match: {entity_text}"

        return dedent(f"""
        You are a culturally careful assistant.

        Use the image and the retrieved knowledge together.
        The retrieved knowledge is a hint, not a label to repeat blindly.
        If the image clearly supports the exact best match, name that exact entity first and add one concrete visual clue.
        If the image is mixed or uncertain, describe the visible scene concretely instead of switching to a nearby culture or a generic category.
        Do not replace the exact best match with a broader label such as "traditional clothing", "Chinese dress", or "generic festival" when the image supports the exact match.
        Never invent objects, symbols, or background details that are not clearly visible.
        Avoid blank refusals and avoid the phrase "same as baseline".
        Do not answer with only a noun phrase, fragment, one-word reply, or "None".
        Do not repeat the question.
        Do not use all caps.

        Confidence: {retrieval_confidence}
        {target_block}

        Retrieved knowledge:
        {retrieved_context}

        Question:
        {question}

        Answer in one complete sentence of about 18 to 30 words.
        Use normal capitalization and end with a period:
        """).strip()

    def build_high_risk_prompt(
        self,
        question,
        retrieved_context,
        retrieval_confidence="high",
        target_title=None,
        target_country=None,
        target_facet=None,
        target_aliases=None
    ):
        entity_text = self._entity_instruction(
            target_title=target_title,
            target_country=target_country,
            target_facet=target_facet,
            target_aliases=target_aliases
        )

        target_block = ""
        if entity_text:
            target_block = f"Best match: {entity_text}"

        return dedent(f"""
        You are a careful cultural reasoning assistant.

        The retrieved match is high-risk because the image can resemble multiple traditions.
        Use the image first.
        Use the retrieved knowledge only as a guarded hint.
        If the image clearly supports the exact best match, say it simply and add one concrete visual clue.
        If the image is ambiguous, describe only what is visibly supported.
        Do not swap the best match for a neighboring tradition or a generic category.
        Do not invent symbols, background details, or a different tradition.
        If the best match is one of the known confusable entities, prefer the exact title only when the image supports it.
        Avoid blanket refusals and avoid the phrase "same as baseline".
        Do not answer with only a fragment, one word, or "None".
        Do not repeat the question.
        Do not use all caps.

        Confidence: {retrieval_confidence}
        {target_block}

        Retrieved knowledge:
        {retrieved_context}

        Question:
        {question}

        Answer in one complete sentence of about 15 to 25 words.
        Use normal capitalization and end with a period:
        """).strip()

    def build_cautious_rag_prompt(
        self,
        question,
        retrieved_context,
        retrieval_confidence="medium",
        target_title=None,
        target_country=None,
        target_facet=None,
        target_aliases=None
    ):
        entity_text = self._entity_instruction(
            target_title=target_title,
            target_country=target_country,
            target_facet=target_facet,
            target_aliases=target_aliases
        )

        target_block = ""
        if entity_text:
            target_block = f"Possible match: {entity_text}"

        return dedent(f"""
        You are a careful cultural reasoning assistant.

        Use the image first.
        Use the retrieved knowledge only as a hint.
        If the image is ambiguous, still give a concrete visual description.
        If the evidence is weak or mixed, do not force a cultural label.
        If the retrieved context strongly suggests a specific entity, mention that exact entity carefully.
        Never invent objects, symbols, or background details that are not clearly visible.
        Avoid blanket refusals and avoid the phrase "same as baseline".
        Do not answer with only a fragment, a one-word reply, or "None".
        Do not repeat the question.
        Do not use all caps.

        Confidence: {retrieval_confidence}
        {target_block}

        Retrieved knowledge:
        {retrieved_context}

        Question:
        {question}

        Answer briefly in one complete sentence of about 15 to 25 words.
        Use normal capitalization and end with a period:
        """).strip()

    def build_low_confidence_prompt(self, question):
        return dedent(f"""
        You are a careful vision-language assistant.

        Retrieval was weak, so answer from the image only.
        Describe the most visible details clearly.
        Do not guess a culture from weak evidence.
        Do not invent symbols, labels, or rituals that are not visible.
        Do not answer with only a fragment, a one-word reply, or "None".
        If the object only resembles a cultural item, describe the object plainly instead of naming the tradition.
        Do not repeat the question.
        Do not use all caps.
        Do not say "same as baseline".

        Question:
        {question}

        Answer in one complete sentence of about 12 to 20 words.
        Use normal capitalization and end with a period:
        """).strip()

    def build_entity_repair_prompt(
        self,
        question,
        retrieved_context,
        target_title=None,
        target_country=None,
        target_facet=None,
        target_aliases=None
    ):
        entity_text = self._entity_instruction(
            target_title=target_title,
            target_country=target_country,
            target_facet=target_facet,
            target_aliases=target_aliases
        )

        target_block = ""
        if entity_text:
            target_block = f"Best match: {entity_text}"

        return dedent(f"""
        You are revising an answer for clarity.

        Rewrite the answer as a complete, well-formed sentence.
        Keep only what is supported by the visible scene and the retrieved context.
        If the best match is clearly supported, use the exact target entity name.
        If the image is uncertain, do not force the label; stay close to the visible scene.
        Do not invent extra symbols or a different tradition.
        Do not switch to a different culture.
        Do not leave the answer cut off.
        Do not use all caps.
        Do not repeat the question.
        Do not say "same as baseline".

        {target_block}

        Retrieved context:
        {retrieved_context}

        Question:
        {question}

        Answer in one complete sentence of about 18 to 30 words.
        End with a period:
        """).strip()

    def preview_prompt(self, prompt):
        print("\n")
        print("=" * 60)
        print("PROMPT PREVIEW")
        print("=" * 60)
        print(prompt)
        print("=" * 60)
        print("\n")


if __name__ == "__main__":
    builder = PromptBuilder()

    question = "What does this festival symbolize?"

    context = """
CULTURAL ENTRY 1
Disambiguation Notes: festival-related visual evidence only
Keywords: holi, colors, spring
Visual Cues: colored powder, crowd
Associated Objects: gulal, water guns
"""

    baseline_prompt = builder.build_baseline_prompt(question)

    print("\n[BASELINE PROMPT]\n")
    builder.preview_prompt(baseline_prompt)

    rag_prompt = builder.build_rag_prompt(
        question=question,
        retrieved_context=context,
        retrieval_confidence="high",
        target_title="Holi",
        target_country="India",
        target_facet="festival",
        target_aliases=["Holi", "festival of colors"]
    )

    print("\n[RAG PROMPT]\n")
    builder.preview_prompt(rag_prompt)