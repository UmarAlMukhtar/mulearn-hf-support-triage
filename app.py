"""Gradio demo for the trained support message classifier."""

import json
import os
from pathlib import Path

import spaces
import gradio as gr

from tensor_model import TensorTriage

MODEL = json.loads(
    (Path(__file__).resolve().parent / "artifacts" / "model.json").read_text(
        encoding="utf-8"
    )
)
TRIAGE = TensorTriage(MODEL, device=os.environ.get("TRIAGE_DEVICE", "cuda"))
LABELS = {
    "bug_report": "Bug report",
    "feature_request": "Feature request",
    "usage_question": "Usage question",
    "praise": "Praise",
}


@spaces.GPU(duration=5)
def classify(message: str) -> tuple[dict[str, float], str]:
    try:
        scores = TRIAGE.predict(message)
    except ValueError as error:
        return {}, str(error)

    display_scores = {LABELS[label]: score for label, score in scores.items()}
    best = max(display_scores, key=display_scores.__getitem__)
    return display_scores, (
        f"**Suggested category:** {best}. The bars show relative model scores. "
        "They are uncalibrated, so a high score can still be wrong."
    )


with gr.Blocks(title="Support message triage") as demo:
    gr.Markdown(
        "# Support message triage\n"
        "Sort a short English support message into one of four categories. "
        "Use a fictional message without personal or account details."
    )
    with gr.Row():
        with gr.Column(min_width=280):
            message = gr.Textbox(
                label="Support message",
                placeholder="The export button stopped working after the update.",
                lines=5,
            )
            classify_button = gr.Button("Classify", variant="primary")
        with gr.Column(min_width=280):
            result = gr.Label(label="Category scores", num_top_classes=4)
            explanation = gr.Markdown("Classify a message to see the suggested category.")

    gr.Examples(
        examples=[
            ["The calendar crashes when I open a recurring event."],
            ["Please add an option to export all workspaces in one file."],
            ["How do I invite someone to my team?"],
            ["The new search is fantastic. Thanks for making it so fast!"],
        ],
        inputs=[message],
        label="Try an example",
    )
    gr.Markdown(
        "This educational model learns from synthetic English examples and treats "
        "the message as a bag of words. It can miss context, sarcasm, and mixed "
        "intents. Review suggestions yourself before routing support tickets. "
        "Built with Codex assistance."
    )

    classify_button.click(
        classify, inputs=[message], outputs=[result, explanation], api_name="classify"
    )
    message.submit(classify, inputs=[message], outputs=[result, explanation], api_visibility="private")


if __name__ == "__main__":
    demo.launch()
