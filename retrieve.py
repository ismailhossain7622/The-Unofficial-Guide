"""
retrieve.py — Milestone 4: Semantic retrieval over the ChromaDB store.

Provides retrieve(query, k) used by the rest of the pipeline, and a CLI test
mode that runs the evaluation-plan questions and prints the top chunks with
their distance scores so retrieval can be inspected before generation is added.

Run:  python retrieve.py            # runs the built-in retrieval test
      python retrieve.py "your question here"
"""

import sys

from sentence_transformers import SentenceTransformer

from embed import COLLECTION_NAME, EMBED_MODEL, get_collection

TOP_K = 4

# Lazily-initialized singletons so the model loads only once per process.
_model = None
_collection = None


def _ensure_loaded():
    global _model, _collection
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    if _collection is None:
        _collection = get_collection()
    return _model, _collection


def retrieve(query, k=TOP_K):
    """Return the top-k chunks for a query.

    Each result: {text, source, chunk_index, distance}. Lower distance = closer
    (cosine distance, so 0 = identical, ~1 = unrelated).
    """
    model, collection = _ensure_loaded()
    query_emb = model.encode([query], normalize_embeddings=True).tolist()
    res = collection.query(query_embeddings=query_emb, n_results=k)

    results = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        results.append({
            "text": doc,
            "source": meta["source"],
            "chunk_index": meta["chunk_index"],
            "distance": dist,
        })
    return results


# The 5 evaluation-plan questions from planning.md.
EVAL_QUESTIONS = [
    "What maintenance problems have been reported at 147-40 Archer Avenue?",
    "How much does a private room near Queens College typically cost per month?",
    "Is the area around Queens College safe to walk at night?",
    "How long is the commute to Queens College from Elmont by bus?",
    "When can students find parking easily near campus?",
]


def _print_results(query, results):
    print(f"\nQuery: {query}")
    print("=" * 70)
    for i, r in enumerate(results, 1):
        print(f"[{i}] {r['source']} (chunk {r['chunk_index']}) "
              f"| distance: {r['distance']:.3f}")
        text = r["text"]
        print("    " + (text[:280] + "..." if len(text) > 280 else text))
    print()


def main():
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        _print_results(query, retrieve(query))
        return

    print("Running retrieval test on evaluation-plan questions (top-"
          f"{TOP_K})...")
    for q in EVAL_QUESTIONS:
        _print_results(q, retrieve(q))


if __name__ == "__main__":
    main()
