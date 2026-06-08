# planning.md — The Unofficial Guide

## Domain

This guide covers **off-campus student housing around Queens College (CUNY) in Flushing/Jamaica, Queens, NYC**. It pulls together the kind of practical, lived-experience knowledge students share with each other but that never appears in official CUNY housing material: which buildings have chronic maintenance problems, what landlords are actually like, realistic rent for a private room, how long the commute really takes by bus, whether the area is safe to walk at night, and how hard parking is.

This knowledge is hard to find through official channels because Queens College is a commuter school with no real on-campus housing program — the college does not vet or review the private apartments students rent. The real picture is scattered across building violation reports, Reddit threads, roommate-search posts, and landlord reviews. This system makes that scattered, anecdotal knowledge searchable and answerable with citations.

## Documents

10 plain-text documents collected in `docs/`, chosen to cover different subtopics (not 10 sources saying the same thing):

| File | Subtopic | Source type |
|------|----------|-------------|
| `Building Quality & Maintenance.txt` | Violations, pests, hot water, safety at 147-40 Archer Ave | Building insights / violation report |
| `Housing cost.txt` | Rent range for private rooms near campus | Listing summary |
| `Landlord behavior.txt` | A specific landlord review (Reid Property Management) | Review |
| `Location & Housing Search Advice.txt` | Living far out on a bus route vs. near campus | Forum advice |
| `Maintenance Issues & Landlord Behavior.txt` | Tenant dealing with repairs, harassment, Housing Court | Forum thread |
| `Parking & Commute Experience.txt` | Street parking availability and timing near campus | Student reports |
| `Shared Housing Environment.txt` | A roommate-search "about me" post | Roommate post |
| `Traffic & Commuting Challenges.txt` | Commute times from Elmont and Brooklyn | Student reports |
| `location&transportation.txt` | Suburban feel, nearest train (7 train), travel times | Forum post |
| `safety.txt` | Safety walking at night in Flushing | Multiple student replies |

**Why this mix:** documents range from a long, dense violation report (Building Quality) to one- and two-sentence opinion snippets (Housing cost, Shared Housing). That mix of lengths is the single most important fact driving the chunking strategy below.

## Chunking Strategy

**Chunk size: ~500 characters. Overlap: ~100 characters (20%). Split on paragraph/sentence boundaries, not mid-sentence.**

Reasoning:
- Most documents are **short** (200–700 characters) — a single review or forum reply that is already one complete thought. For these, the whole document is one chunk; splitting them further would create fragments like *"He's also always available if something needs fixing"* that lose the landlord's name and recommendation.
- One document is **long and dense** (`Building Quality & Maintenance.txt`, ~2,500 characters, multiple distinct topics: pests, hot water, parking-report penalty, construction-era violations). This one genuinely needs to be split so a query about "roach infestations" doesn't have to compete against an unrelated paragraph about a 2019 construction safety citation in the same embedding.
- **~500 chars** is small enough to keep the long document's topics separable, but large enough that a short review stays intact as one chunk.
- **100-char overlap** protects facts that straddle a boundary — e.g., if "active violations related to pest infestations" ends one chunk and "in multiple apartments (1604, 1504, 2513)" starts the next, overlap keeps the apartment numbers attached to the word "infestations" in at least one chunk.

How I'd know the size is wrong:
- *Too small:* retrieval returns sentence fragments; the LLM can't tell who a review is about.
- *Too large:* a query about parking pulls back the whole Building Quality report, and the parking sentence is diluted by 2,000 chars of unrelated text → high distance score, vague answer.

## Retrieval Approach

- **Embedding model:** `all-MiniLM-L6-v2` via `sentence-transformers` — local, no API key, no rate limits, 384-dim, fast on CPU. Good enough for short English opinion text.
- **Vector store:** ChromaDB (local, persistent).
- **top-k = 4.** With a small corpus (~15–25 chunks expected), k=4 gives the LLM enough context to corroborate a claim across sources without flooding the prompt with loosely related chunks. Too few (k=1–2) risks missing the one relevant chunk; too many drags in off-topic text and raises the chance the LLM answers from a weak match.

Semantic search works here even when query words don't match the document because the embedding captures meaning — a query for "is it dangerous to walk at night" matches *"I was never worried about walking around after my night classes"* despite sharing almost no exact words.

**If cost weren't a constraint (production):** I'd weigh a larger API model (e.g., OpenAI `text-embedding-3-large` or Voyage) for better accuracy on domain jargon like building/violation terms; longer context for whole-thread chunks; and **multilingual** support, which matters a lot here — Flushing is heavily Chinese-speaking and a lot of real housing knowledge (and reviews) would be in Mandarin. MiniLM is English-centric and would miss those. Tradeoff: API latency, per-query cost, and sending data off-device.

## Evaluation Plan

| # | Test question | Expected (ground-truth) answer |
|---|---------------|-------------------------------|
| 1 | What maintenance problems have been reported at 147-40 Archer Avenue? | Active roach infestations in multiple apartments (1604, 1504, 2513), inadequate hot water in 1604/1504, heating/water 311 complaints, ventilation issues, and a $12,500 ECB penalty for a missing parking-structure report. |
| 2 | How much does a private room near Queens College typically cost per month? | Around $1,200/month; student budgets range ~$800–$1,500/month. |
| 3 | Is the area around Queens College safe to walk at night? | Generally yes — students say it's quiet and safe, but secluded; standard precautions (don't flash a wallet/laptop) advised. |
| 4 | How long is the commute to Queens College from Elmont by bus? | About 1 hour and 14 minutes, with heavy traffic around campus. |
| 5 | When can students find parking easily near campus? | If arriving before ~7:45 AM; free street parking near Reeves Avenue, usually under 10 minutes to find a spot. |

Each has a specific, checkable answer (a number, a place, or a named condition) rather than a subjective judgment.

## Anticipated Challenges

1. **Tiny corpus / thin coverage.** Many subtopics are covered by a single sentence. A reworded query that doesn't semantically match that one sentence will retrieve nothing useful, and there's no second source to fall back on. (Likely failure case.)
2. **The Building Quality report dominates retrieval.** It's far longer and denser than every other doc, so even after chunking its embeddings may crowd out short reviews for borderline queries (e.g., a generic "is the building good?").
3. **Facts split across chunk boundaries** in the long report (apartment numbers separated from the violation they belong to) → partial answers.
4. **No source dates / inconsistent voice.** Some docs are first-person reviews, one is a roommate "about me" post that isn't really housing advice and could be retrieved off-topic.

## AI Tool Plan

- **Ingestion + chunking (`ingest.py`):** I'll give Claude the *Documents* and *Chunking Strategy* sections plus the file list, and ask it to implement a loader that reads every `.txt` in `docs/`, strips leftover quote artifacts/whitespace, and a `chunk_text()` that does ~500-char chunks with 100-char overlap on sentence boundaries, attaching `source` filename metadata. I'll verify by printing 5 chunks and confirming short docs stay whole.
- **Embedding + retrieval (`embed.py` / `retrieve.py`):** I'll give Claude the *Retrieval Approach* section and ask it to embed chunks with `all-MiniLM-L6-v2`, store them in ChromaDB with metadata, and write a `retrieve(query, k=4)` returning chunks + distances. I'll review any unfamiliar ChromaDB calls and ask for explanations.
- **Generation + interface (`query.py` / `app.py`):** I'll give Claude my grounding requirement (answer from retrieved context only, refuse when unsupported, cite sources) and the Gradio skeleton, and ask it to wire Groq `llama-3.3-70b-versatile` to the retriever. I'll check that the system prompt *enforces* grounding and that source attribution is appended programmatically, not left to the model.
- **What I will NOT delegate:** writing this `planning.md`, choosing chunk size/overlap/top-k, and judging evaluation accuracy.

## Architecture

```
                 docs/*.txt
                     │
            ┌────────▼─────────┐
            │ Document Ingestion│   load + clean raw text
            │   (Python, ingest.py)
            └────────┬─────────┘
                     │ cleaned text + source metadata
            ┌────────▼─────────┐
            │     Chunking      │   ~500 chars, 100 overlap,
            │  (chunk_text())   │   sentence-boundary aware
            └────────┬─────────┘
                     │ chunks
            ┌────────▼─────────┐
            │ Embedding + Store │   all-MiniLM-L6-v2  →  ChromaDB
            │ (sentence-transformers / Chroma)
            └────────┬─────────┘
                     │ vectors + metadata
   user query ─►┌────▼─────────┐
                │   Retrieval   │   top-k = 4 semantic search
                │ (Chroma query)│
                └────┬─────────┘
                     │ top chunks + sources
            ┌────────▼─────────┐
            │    Generation     │   Groq llama-3.3-70b-versatile
            │ grounded prompt + │   answer ONLY from context,
            │ source attribution│   refuse if unsupported
            └────────┬─────────┘
                     │
                Answer + cited sources  (Gradio UI / CLI)
```
