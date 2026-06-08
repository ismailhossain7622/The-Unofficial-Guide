"""
embed.py — Milestone 4: Embed chunks and load them into ChromaDB.

Reads chunks.json (produced by ingest.py), embeds each chunk with the local
all-MiniLM-L6-v2 model, and stores them in a persistent ChromaDB collection
with source metadata (filename + chunk position) for later attribution.

Run:  python embed.py
"""

import json
import os

import chromadb
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = "chunks.json"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "unofficial_guide"
EMBED_MODEL = "all-MiniLM-L6-v2"


def load_chunks(path=CHUNKS_FILE):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_collection(reset=False):
    """Return a persistent ChromaDB collection, optionally recreating it."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    # cosine distance is well-suited to normalized sentence embeddings
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def main():
    if not os.path.exists(CHUNKS_FILE):
        raise SystemExit("chunks.json not found — run `python ingest.py` first.")

    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks. Loading embedding model "
          f"'{EMBED_MODEL}'...")

    model = SentenceTransformer(EMBED_MODEL)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True,
                              normalize_embeddings=True).tolist()

    collection = get_collection(reset=True)
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"source": c["source"], "chunk_index": c["chunk_index"]}
                   for c in chunks],
    )

    print(f"Embedded and stored {collection.count()} chunks in "
          f"ChromaDB at '{CHROMA_DIR}/' (collection: {COLLECTION_NAME}).")


if __name__ == "__main__":
    main()
