# vlm/baseline.py

from vlm.prompt_builder import PromptBuilder
from vlm.llava_inference import LLaVAInference


class BaselineVLM:
    """
    Baseline Vision-Language pipeline
    WITHOUT retrieval augmentation.
    """

    def __init__(self):

        print("\n[INFO] Initializing baseline VLM...")

        # =================================================
        # PROMPT BUILDER
        # =================================================

        self.prompt_builder = PromptBuilder()

        # =================================================
        # LLaVA ENGINE
        # =================================================

        self.llava = LLaVAInference()

        print("[INFO] Baseline VLM ready.")

    # =====================================================
    # GENERATE BASELINE ANSWER
    # =====================================================

    def generate_answer(
        self,
        image_path,
        question
    ):
        """
        Generate answer WITHOUT retrieval.
        """

        # -------------------------------------------------
        # BUILD BASELINE PROMPT
        # -------------------------------------------------

        prompt = (
            self.prompt_builder
            .build_baseline_prompt(
                question
            )
        )

        # -------------------------------------------------
        # GENERATE RESPONSE
        # -------------------------------------------------

        raw_response = self.llava.generate(
            image_path=image_path,
            prompt=prompt
        )

        # -------------------------------------------------
        # CLEAN RESPONSE
        # -------------------------------------------------

        cleaned_response = (
            self.llava.clean_response(
                raw_response
            )
        )

        return {

            "question": question,

            "prompt": prompt,

            "response": cleaned_response
        }

    # =====================================================
    # DEBUG / PREVIEW
    # =====================================================

    @staticmethod
    def display_result(result):
        """
        Pretty print result.
        """

        print("\n")
        print("=" * 60)
        print("BASELINE VLM RESULT")
        print("=" * 60)

        print("\nQUESTION:\n")
        print(result["question"])

        print("\nRESPONSE:\n")
        print(result["response"])

        print("\n")
        print("=" * 60)


# =========================================================
# TESTING
# =========================================================

if __name__ == "__main__":

    # =====================================================
    # SAMPLE IMAGE
    # =====================================================

    image_path = (
        "data/test_images/sample.jpg"
    )

    # =====================================================
    # SAMPLE QUESTION
    # =====================================================

    question = (
        "What cultural symbolism is shown "
        "in this image?"
    )

    # =====================================================
    # LOAD BASELINE SYSTEM
    # =====================================================

    baseline = BaselineVLM()

    # =====================================================
    # GENERATE ANSWER
    # =====================================================

    try:

        result = baseline.generate_answer(
            image_path=image_path,
            question=question
        )

        baseline.display_result(
            result
        )

    except Exception as e:

        print("\n[ERROR]")
        print(e)