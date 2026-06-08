"""
query.py — Milestone 5: Grounded answer generation.

Retrieves the top-k chunks for a question, then asks Groq's
llama-3.3-70b-versatile to answer USING ONLY those chunks. Grounding is
enforced two ways:
  1. A system prompt that forbids outside knowledge and requires a refusal
     ("I don't have enough information on that.") when the context is
     insufficient.
  2. Source attribution is appended PROGRAMMATICALLY from retrieval metadata,
     so citations are guaranteed regardless of what the model writes.

Run:  python query.py "your question here"

Requires GROQ_API_KEY in a .env file (see .env.example).
"""

import os
import sys

from dotenv import load_dotenv
from groq import Groq

from retrieve import retrieve, TOP_K

load_dotenv()

MODEL = "llama-3.3-70b-versatile"
REFUSAL = "I don't have enough information on that."

SYSTEM_PROMPT = (
    "You are The Unofficial Guide, a Q&A assistant for off-campus student "
    "housing near Queens College. Answer the user's question using ONLY the "
    "information in the provided context documents below. Do NOT use any prior "
    "knowledge, and do NOT guess or fill gaps with general assumptions. "
    f"If the context does not contain enough information to answer, reply "
    f"EXACTLY with: \"{REFUSAL}\" Keep answers concise and factual, and quote "
    "specific details (numbers, names, places) from the context when relevant."
)


def build_context(chunks):
    """Format retrieved chunks into a numbered, source-labeled context block."""
    blocks = []
    for i, c in enumerate(chunks, 1):
        blocks.append(f"[Document {i} — source: {c['source']}]\n{c['text']}")
    return "\n\n".join(blocks)


def ask(question, k=TOP_K):
    """End-to-end: retrieve -> ground -> generate. Returns answer + sources."""
    chunks = retrieve(question, k=k)
    context = build_context(chunks)

    user_prompt = (
        f"Context documents:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above."
    )

    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    completion = client.chat.completions.create(
        model=MODEL,
        temperature=0,  # deterministic, reduces drift from the context
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    answer = completion.choices[0].message.content.strip()

    # Programmatic source attribution: unique sources, in retrieval order.
    # Suppressed on a refusal, since no document actually supported an answer.
    sources = []
    if answer != REFUSAL:
        for c in chunks:
            if c["source"] not in sources:
                sources.append(c["source"])

    return {
        "answer": answer,
        "sources": sources,
        "chunks": chunks,
    }


def main():
    if len(sys.argv) < 2:
        print('Usage: python query.py "your question here"')
        raise SystemExit(1)

    question = " ".join(sys.argv[1:])
    result = ask(question)

    print(f"\nQ: {question}\n")
    print(f"A: {result['answer']}\n")
    print("Sources:")
    for s in result["sources"]:
        print(f"  - {s}")


if __name__ == "__main__":
    main()
