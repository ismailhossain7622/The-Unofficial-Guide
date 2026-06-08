"""
ingest.py — Milestone 3: Document ingestion + chunking pipeline.

Loads every .txt document in docs/, cleans it, and splits it into chunks
following the strategy in planning.md:
    - target ~500 characters per chunk
    - ~100 character overlap (20%)
    - split on sentence boundaries, never mid-sentence
    - short documents (< target) stay as a single whole chunk

Each chunk carries metadata: its source filename and its position (index)
within that document. Uses only the standard library so it runs before any
pip install.

Run:  python ingest.py
"""

import html
import json
import os
import re
import unicodedata

DOCS_DIR = "docs"
OUTPUT_FILE = "chunks.json"

CHUNK_SIZE = 500      # target characters per chunk
CHUNK_OVERLAP = 100   # characters of overlap between adjacent chunks


def load_documents(docs_dir=DOCS_DIR):
    """Load every .txt file in docs_dir. Returns list of (filename, raw_text)."""
    docs = []
    for name in sorted(os.listdir(docs_dir)):
        if not name.lower().endswith(".txt"):
            continue
        path = os.path.join(docs_dir, name)
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            docs.append((name, f.read()))
    return docs


def clean_text(text):
    """Strip artifacts so only substantive content remains.

    - decode HTML entities (&amp;, &#39;, &nbsp;)
    - normalize smart quotes / unicode punctuation to ASCII
    - drop stray wrapping quotes that came from copy-pasting forum posts
    - collapse runs of whitespace and blank lines
    """
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)

    # Normalize curly quotes/dashes that show up in pasted forum text.
    replacements = {
        "‘": "'", "’": "'",
        "“": '"', "”": '"',
        "–": "-", "—": "-",
        " ": " ",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)

    # Collapse internal whitespace; preserve paragraph breaks.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    # Trim leading/trailing whitespace and stray wrapping quote marks.
    text = text.strip().strip('"').strip()
    return text


def split_sentences(text):
    """Lightweight sentence splitter: break after . ! ? followed by space."""
    # Split on sentence-ending punctuation while keeping the punctuation.
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into ~chunk_size character chunks on sentence boundaries.

    Short documents return a single chunk. Overlap is achieved by re-including
    trailing sentences of the previous chunk until ~`overlap` chars are carried.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    sentences = split_sentences(text)
    chunks = []
    current = ""

    for sent in sentences:
        # If a single sentence is longer than chunk_size, hard-split it.
        if len(sent) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            for i in range(0, len(sent), chunk_size - overlap):
                chunks.append(sent[i:i + chunk_size].strip())
            continue

        if len(current) + len(sent) + 1 <= chunk_size:
            current = (current + " " + sent).strip()
        else:
            chunks.append(current.strip())
            # Start the next chunk with overlap from the tail of the last one.
            tail = current[-overlap:]
            # Trim the overlap back to a word boundary so it reads cleanly.
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            current = (tail + " " + sent).strip()

    if current.strip():
        chunks.append(current.strip())

    return [c for c in chunks if len(c) > 0]


def build_chunks(docs_dir=DOCS_DIR):
    """Full pipeline: load -> clean -> chunk. Returns list of chunk dicts."""
    all_chunks = []
    for filename, raw in load_documents(docs_dir):
        cleaned = clean_text(raw)
        for idx, chunk in enumerate(chunk_text(cleaned)):
            all_chunks.append({
                "id": f"{filename}::{idx}",
                "text": chunk,
                "source": filename,
                "chunk_index": idx,
            })
    return all_chunks


def main():
    chunks = build_chunks()

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    # --- Verification: required by Milestone 3 ---
    n_docs = len({c["source"] for c in chunks})
    print(f"Loaded {n_docs} documents -> {len(chunks)} chunks "
          f"(saved to {OUTPUT_FILE})\n")

    print("Chunks per document:")
    counts = {}
    for c in chunks:
        counts[c["source"]] = counts.get(c["source"], 0) + 1
    for src, n in sorted(counts.items()):
        print(f"  {n:>2}  {src}")

    print("\n5 representative chunks:\n" + "=" * 60)
    sample_idx = [0, len(chunks) // 4, len(chunks) // 2,
                  3 * len(chunks) // 4, len(chunks) - 1]
    for i in sorted(set(sample_idx)):
        c = chunks[i]
        print(f"\n[{c['id']}]  ({len(c['text'])} chars)")
        print(c["text"])
        print("-" * 60)


if __name__ == "__main__":
    main()
