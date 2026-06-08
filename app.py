"""
app.py — Milestone 5: Gradio query interface for The Unofficial Guide.

Run:  python app.py
Then open http://localhost:7860
"""

import gradio as gr

from query import ask


def handle_query(question):
    if not question or not question.strip():
        return "Please enter a question.", ""
    result = ask(question)
    sources = "\n".join(f"• {s}" for s in result["sources"])
    return result["answer"], sources


with gr.Blocks(title="The Unofficial Guide") as demo:
    gr.Markdown(
        "# 🏠 The Unofficial Guide\n"
        "Ask about off-campus housing near **Queens College** — building "
        "quality, landlords, rent, commute, parking, and safety. Answers come "
        "only from real student-shared documents, with sources cited."
    )
    inp = gr.Textbox(
        label="Your question",
        placeholder="e.g. Is the area around Queens College safe at night?",
    )
    btn = gr.Button("Ask", variant="primary")
    answer = gr.Textbox(label="Answer", lines=8)
    sources = gr.Textbox(label="Retrieved from", lines=4)

    btn.click(handle_query, inputs=inp, outputs=[answer, sources])
    inp.submit(handle_query, inputs=inp, outputs=[answer, sources])

    gr.Examples(
        examples=[
            "What maintenance problems have been reported at 147-40 Archer Avenue?",
            "How much does a private room near Queens College cost per month?",
            "Is the area around Queens College safe to walk at night?",
            "How long is the commute from Elmont by bus?",
            "What is the dining hall food like?",  # out-of-scope -> refusal
        ],
        inputs=inp,
    )


if __name__ == "__main__":
    demo.launch()
