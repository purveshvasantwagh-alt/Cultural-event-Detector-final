import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import tempfile

import streamlit as st
from PIL import Image

from main import CultureAwareRAGSystem
from evaluation.evaluator import CulturalEvaluator


st.set_page_config(
    page_title="Culture-Aware Multimodal RAG",
    page_icon="🌍",
    layout="wide"
)


@st.cache_resource
def load_system():
    system = CultureAwareRAGSystem()
    evaluator = CulturalEvaluator()
    return system, evaluator


def run_cultural_rag(system, image, question, top_k=3):
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp_file:
        image.save(temp_file.name)
        image_path = temp_file.name

    try:
        results = system.compare_baseline_vs_rag(
            image_path=image_path,
            question=question,
            top_k=top_k
        )
        return results
    finally:
        if os.path.exists(image_path):
            os.remove(image_path)


def main():
    st.title("🌍 Culture-Aware Multimodal RAG System")
    st.caption(
        "A lightweight retrieval-augmented pipeline for culturally grounded VLM answers."
    )

    system, evaluator = load_system()

    col1, col2 = st.columns(2)

    with col1:
        uploaded = st.file_uploader(
            "Upload a cultural image",
            type=["jpg", "jpeg", "png", "webp"]
        )
        question = st.text_area(
            "Ask a cultural question",
            placeholder="What cultural symbolism is represented in this image?",
            height=120
        )
        top_k = st.slider("Top-k retrieved contexts", 1, 5, 3)
        run_button = st.button("Run Baseline vs RAG")

    with col2:
        st.markdown("### Example question styles")
        st.write("- What does this festival symbolize?")
        st.write("- Which culture is represented here?")
        st.write("- What ritual or ceremony is shown?")
        st.write("- What traditional clothing is visible?")

    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)
    else:
        image = None

    if run_button:
        if image is None:
            st.error("Please upload an image first.")
            return

        if not question.strip():
            st.error("Please enter a question.")
            return

        with st.spinner("Running baseline and RAG inference..."):
            try:
                results = run_cultural_rag(
                    system=system,
                    image=image,
                    question=question,
                    top_k=top_k
                )

                baseline_answer = results["baseline"]["response"]
                rag_answer = results["rag"]["response"]
                retrieved_context = results["rag"]["retrieved_context"]

                eval_result = evaluator.evaluate(
                    {
                        "baseline_answer": baseline_answer,
                        "rag_answer": rag_answer,
                        "question": question,
                        "retrieved_context": retrieved_context
                    }
                )

                left, right = st.columns(2)

                with left:
                    st.subheader("Baseline Answer")
                    st.write(baseline_answer)

                with right:
                    st.subheader("RAG-Enhanced Answer")
                    st.write(rag_answer)

                st.subheader("Retrieved Cultural Context")
                st.text_area(
                    label="Retrieved context",
                    value=retrieved_context,
                    height=240
                )

                st.subheader("Lightweight Evaluation")
                st.json(eval_result)

            except Exception as e:
                st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()