import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr
import tempfile
import os

from main import CultureAwareRAGSystem
from evaluation.evaluator import CulturalEvaluator


print("\n[INFO] Loading full RAG system...")
system = CultureAwareRAGSystem()
evaluator = CulturalEvaluator()
print("\n[SUCCESS] Gradio app ready.")


def run_cultural_rag(image, question):
    """
    Main Gradio inference pipeline.
    Returns:
    - baseline answer
    - rag answer
    - retrieved context
    - evaluation summary
    """

    if image is None:
        return (
            "Please upload an image.",
            "",
            "",
            "Please upload an image first."
        )

    if not question:
        return (
            "Please enter a question.",
            "",
            "",
            "Please enter a question first."
        )

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp_file:
        image.save(temp_file.name)
        image_path = temp_file.name

    try:
        results = system.compare_baseline_vs_rag(
            image_path=image_path,
            question=question,
            top_k=3
        )

        baseline_answer = results["baseline"]["response"]
        rag_answer = results["rag"]["response"]
        retrieved_context = results["rag"]["retrieved_context"]

        evaluation = evaluator.evaluate(
            {
                "image": "interactive_demo.jpg",
                "question": question,
                "baseline_answer": baseline_answer,
                "rag_answer": rag_answer,
                "retrieved_context": retrieved_context
            }
        )

        summary = evaluator.format_summary(evaluation)

        return (
            baseline_answer,
            rag_answer,
            retrieved_context,
            summary
        )

    except Exception as e:
        return (
            f"ERROR: {str(e)}",
            "",
            "",
            ""
        )

    finally:
        if os.path.exists(image_path):
            os.remove(image_path)


with gr.Blocks(title="Culture-Aware Multimodal RAG") as demo:

    gr.Markdown(
        """
# 🌍 Culture-Aware Multimodal RAG System

### Improving Cultural Understanding in Vision-Language Models

Compare:
- Baseline VLM
- Retrieval-Augmented VLM (RAG)

The system retrieves external cultural knowledge
to improve culturally grounded reasoning.
"""
    )

    with gr.Row():
        image_input = gr.Image(
            type="pil",
            label="Upload Cultural Image"
        )

        question_input = gr.Textbox(
            label="Cultural Question",
            placeholder="Example: What cultural symbolism is represented in this image?",
            lines=3
        )

    run_button = gr.Button("Run Baseline vs RAG Comparison")

    with gr.Row():
        baseline_output = gr.Textbox(label="Baseline VLM Answer", lines=10)
        rag_output = gr.Textbox(label="RAG-Enhanced Answer", lines=10)

    retrieved_context_output = gr.Textbox(
        label="Retrieved Cultural Context",
        lines=15
    )

    evaluation_output = gr.Textbox(
        label="Evaluation Summary",
        lines=12
    )

    run_button.click(
        fn=run_cultural_rag,
        inputs=[image_input, question_input],
        outputs=[baseline_output, rag_output, retrieved_context_output, evaluation_output]
    )

    gr.Markdown(
        """
## Example Questions

- What does this festival symbolize?
- Which culture is represented here?
- What traditional meaning does this clothing have?
- What ritual or ceremony is shown?
- What symbolic colors appear in this image?
"""
    )


if __name__ == "__main__":
    demo.launch(share=False)
