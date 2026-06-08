# The Unofficial Guide — Off-Campus Housing near Queens College

A Retrieval-Augmented Generation (RAG) system that answers plain-language
questions about off-campus student housing around Queens College (CUNY) in
Flushing/Jamaica, Queens — using only real, student-shared documents, with
source citations on every answer.

> Spec: see [planning.md](planning.md), written before any code.

---

## Domain and Document Sources

**Domain:** off-campus housing around Queens College — building quality,
landlords, rent, commute, parking, and safety. Queens College is a commuter
school with no vetted on-campus housing program, so the practical truth about
where to live lives in scattered building-violation reports, Reddit threads,
roommate posts, and landlord reviews — never in official CUNY material. This
system makes that scattered knowledge searchable and answerable.

**Sources (10 documents in [`docs/`](docs/)):**

| File                                         | Subtopic                                                  | Source type                          |
| -------------------------------------------- | --------------------------------------------------------- | ------------------------------------ |
| `Building Quality & Maintenance.txt`         | Violations, pests, hot water, safety at 147-40 Archer Ave | Building insights / violation report |
| `Housing cost.txt`                           | Rent range for private rooms near campus                  | Listing summary                      |
| `Landlord behavior.txt`                      | Review of Reid Property Management                        | Review                               |
| `Location & Housing Search Advice.txt`       | Living far out on a bus route vs. near campus             | Forum advice                         |
| `Maintenance Issues & Landlord Behavior.txt` | Tenant handling repairs, harassment, Housing Court        | Forum thread                         |
| `Parking & Commute Experience.txt`           | Street parking availability and timing                    | Student reports                      |
| `Shared Housing Environment.txt`             | Roommate-search "about me" post                           | Roommate post                        |
| `Traffic & Commuting Challenges.txt`         | Commute times from Elmont and Brooklyn                    | Student reports                      |
| `location&transportation.txt`                | Suburban feel, nearest train, travel times                | Forum post                           |
| `safety.txt`                                 | Safety walking at night in Flushing                       | Student replies                      |

---

## Pipeline

```
docs/*.txt → clean → chunk (~500 chars / 100 overlap) → embed (all-MiniLM-L6-v2)
          → ChromaDB → top-4 semantic search → Groq llama-3.3-70b (grounded) → answer + sources
```

| Stage                    | File                         | Tool                            |
| ------------------------ | ---------------------------- | ------------------------------- |
| Ingestion + chunking     | [`ingest.py`](ingest.py)     | Python stdlib                   |
| Embedding + vector store | [`embed.py`](embed.py)       | sentence-transformers, ChromaDB |
| Retrieval                | [`retrieve.py`](retrieve.py) | ChromaDB (cosine)               |
| Grounded generation      | [`query.py`](query.py)       | Groq `llama-3.3-70b-versatile`  |
| Interface                | [`app.py`](app.py)           | Gradio                          |

### Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # paste your free Groq key into .env
python ingest.py              # docs -> chunks.json
python embed.py               # chunks -> ChromaDB
python app.py                 # http://localhost:7860
```

---

## Chunking Strategy and Reasoning

**~500 characters per chunk, ~100 characters (20%) overlap, split on sentence
boundaries; documents shorter than the target stay as a single whole chunk.**

The corpus mixes one long, dense, multi-topic document (the Archer Ave
violation report, ~2,500 chars) with nine short single-thought reviews
(200–700 chars). The strategy adapts to both:

- **Short reviews stay intact.** Splitting a 3-sentence review would create
  fragments like _"He's also always available if something needs fixing"_ that
  lose the landlord's name and the recommendation. So each short doc → 1 chunk.
- **The long report gets split** so a query about "roaches" doesn't compete
  inside one embedding against an unrelated paragraph on 2019 construction
  citations.
- **100-char overlap** keeps facts that straddle a boundary attached — e.g. the
  apartment numbers `(1604, 1504, 2513)` stay near the word "infestations."
  (Verified: the "$12,500 penalty" fact spans a chunk boundary, yet the system
  still answers it correctly thanks to overlap.)

**Result:** 10 documents → **21 chunks**. This is below the "50 chunk"
rule-of-thumb in the assignment, but deliberately so: the entire corpus is only
~7 KB of text and most documents are already 1–3 sentences. Forcing 50+ chunks
would manufacture exactly the fragment problem the guideline warns against.
Chunk-count distribution:

```
 7  Building Quality & Maintenance.txt      1  Parking & Commute Experience.txt
 4  Maintenance Issues & Landlord Behavior  1  Shared Housing Environment.txt
 2  Landlord behavior.txt                    1  Traffic & Commuting Challenges.txt
 2  location&transportation.txt              1  Housing cost.txt
 1  Location & Housing Search Advice.txt     1  safety.txt
```

---

## Sample Chunks

Each chunk carries its source filename and position as metadata.

**1.** `Building Quality & Maintenance.txt` (chunk 0):

> location: Augrented Insights Report for 147-40 Archer Avenue The 29-story,
> 539-unit residential building at 147-40 Archer Avenue in Jamaica, owned by Zef
> Dedrukaj, has experienced numerous maintenance and safety issues since its
> construction in 2017. As of May 2025, the building has active violations
> related to pest infestations, specifically roaches, in multiple apartments
> (1604, 1504, and 2513)...

**2.** `Housing cost.txt` (chunk 0):

> Recent off-campus listings near Queens College show private rooms around
> $1,200 per month, while many students searching for roommates report budgets
> ranging from approximately $800 to $1,500 monthly.

**3.** `safety.txt` (chunk 0):

> I was never worried about walking around after my night classes. Flushing is
> pretty quiet for Queens. We do have security and obviously don't walk around
> flashing your money or laptop all alone at night. You'll be fine! ...

**4.** `Parking & Commute Experience.txt` (chunk 0):

> There should be a decent amount of parking around campus if you're getting to
> campus before 7:45AM or so. One student reported that arriving early makes
> parking manageable around Reeves Avenue. Another student said they usually
> found free street parking and rarely spent more than 10 minutes looking.

**5.** `Landlord behavior.txt` (chunk 0):

> Robert Reid with Reid Property Management has been nothing but amazing as my
> landlord. He keeps his properties clean but is also pretty strict on no
> parties... they are super central, fairly affordable, and super clean. He
> cleans and paints his places in between new tenants... I would 110% recommend.

---

## Embedding Model & Production Tradeoffs

**Model used:** `all-MiniLM-L6-v2` (sentence-transformers) — 384-dim, runs
locally on CPU, no API key, no rate limits, fast. Good fit for short English
opinion text and a zero-cost course project.

**If deploying for real users (cost no object), I'd weigh:**

- **Accuracy on domain-specific text** — a larger model (e.g. OpenAI
  `text-embedding-3-large`, Voyage) would better separate bureaucratic
  violation-report language from casual reviews; MiniLM put the formal Archer Ave
  report at a noticeably higher distance (0.39) than the chatty reviews (0.13–0.26).
- **Multilingual support** — _the biggest gap here._ Flushing is heavily
  Mandarin-speaking, and a lot of genuine housing knowledge/reviews would be in
  Chinese. MiniLM is English-centric and would silently miss those documents; a
  multilingual model (e.g. `paraphrase-multilingual-mpnet`) would matter a lot.
- **Context length** — longer-context embeddings would let me embed whole forum
  threads as one unit instead of chunking them.
- **Latency vs. privacy** — API models add per-query cost and network latency and
  send user questions off-device; local models keep everything in-house.

---

## Retrieval Test Results

Top-k = 4, cosine distance (0 = identical, ~1 = unrelated). Run with
`python retrieve.py`.

### Query 1 — "What maintenance problems have been reported at 147-40 Archer Avenue?"

All four results came from `Building Quality & Maintenance.txt`:
| Rank | Source (chunk) | Distance |
|------|----------------|----------|
| 1 | Building Quality (0) | 0.393 |
| 2 | Building Quality (6) | 0.418 |
| 3 | Building Quality (1) | 0.418 |
| 4 | Building Quality (2) | 0.435 |

**Why relevant:** every retrieved chunk is from the one document about that
building, and together they cover pests, hot water, and inspection-access
issues — exactly the maintenance topics asked about. Distances are higher than
other queries because the report's formal/legal phrasing is semantically
"further" from a casual question.

### Query 2 — "How much does a private room near Queens College cost per month?"

| Rank | Source (chunk)              | Distance  |
| ---- | --------------------------- | --------- |
| 1    | Housing cost (0)            | **0.129** |
| 2    | location&transportation (0) | 0.451     |
| 3    | Traffic & Commuting (0)     | 0.535     |
| 4    | location&transportation (1) | 0.546     |

**Why relevant:** rank 1 (distance 0.129) is a near-perfect match — it is the
only document that states a dollar figure for rent. Ranks 2–4 are loosely
related Queens-College-area chunks that fill the remaining `k` slots; this is
expected behavior in a tiny corpus and doesn't affect the answer.

### Query 3 — "Is the area around Queens College safe to walk at night?"

| Rank | Source (chunk)              | Distance  |
| ---- | --------------------------- | --------- |
| 1    | safety (0)                  | **0.263** |
| 2    | location&transportation (0) | 0.314     |
| 3    | location&transportation (1) | 0.465     |
| 4    | Traffic & Commuting (0)     | 0.515     |

**Why relevant:** rank 1 directly addresses walking at night ("never worried
about walking around after my night classes"); rank 2 corroborates with "You
can walk alone at night... It's very safe!" Semantic search matched these
despite almost no shared keywords with the query.

All five evaluation queries returned the correct top-1 document, every top-1
distance below 0.5.

---

## How Grounded Generation Is Enforced

Grounding is enforced in **two** ways so it doesn't rely on the model's goodwill
([`query.py`](query.py)):

1. **System prompt** instructs the model to answer _using only_ the provided
   context, forbids prior knowledge and guessing, and requires the exact string
   `"I don't have enough information on that."` when the context is
   insufficient. `temperature=0` keeps responses anchored to the context.
2. **Source attribution is appended programmatically** from each retrieved
   chunk's `source` metadata — not left to the LLM to add. Sources are
   suppressed on a refusal, since no document actually supported an answer.

Verified refusals on out-of-scope questions:

- _"What is the dining hall food like?"_ → "I don't have enough information on that."
- _"How much to rent a whole apartment?"_ → refusal (correctly distinguishes
  _apartment_ from the _private room_ the docs describe).
- _"How expensive is parking?"_ → refusal (does not conflate parking with rent).

---

## Example Responses (with source attribution)

**In-scope #1**

> **Q:** What maintenance problems have been reported at 147-40 Archer Avenue?
> **A:** At 147-40 Archer Avenue, maintenance problems reported include: pest
> infestations (roaches) in apartments 1604, 1504, and 2513; inadequate hot
> water in apartments 1604 and 1504; heating and water supply issues;
> garbage/recycling storage issues; and door/window, flooring, and appliance
> problems.
> **Sources:** Building Quality & Maintenance.txt

**In-scope #2**

> **Q:** Is the area around Queens College safe to walk at night?
> **A:** Yes, the area around Queens College is safe to walk at night. According
> to the documents, "It's very safe!" and "You'll be fine!" as long as you are
> aware of your surroundings and don't display valuables publicly.
> **Sources:** safety.txt, location&transportation.txt, Traffic & Commuting Challenges.txt

**Out-of-scope (refusal)**

> **Q:** What is the dining hall food like at Queens College?
> **A:** I don't have enough information on that.
> **Sources:** _(none)_

---

## Query Interface

A Gradio web UI ([`app.py`](app.py), `python app.py` → http://localhost:7860):

- **Input:** a single textbox, "Your question" (submit by button or Enter).
- **Outputs:** an "Answer" box and a "Retrieved from" box listing the source
  documents the answer drew on. Five example questions are provided as buttons,
  including one out-of-scope question that demonstrates the refusal.

**Sample interaction transcript:**

```
Your question:  How long is the commute to Queens College from Elmont by bus?

Answer:         The commute to Queens College from Elmont by bus takes about
                1 hour and 14 minutes.

Retrieved from: • Traffic & Commuting Challenges.txt
                • Location & Housing Search Advice.txt
                • location&transportation.txt
```

---

## Evaluation Report

| #   | Question                                      | Expected answer                                                                                                              | System response                                                                                                                   | Judgment                                                                                             |
| --- | --------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| 1   | Maintenance problems at 147-40 Archer Avenue? | Roaches in 1604/1504/2513; inadequate hot water in 1604/1504; heating/water 311 complaints; ventilation; $12,500 ECB penalty | Listed roaches in the three apartments, hot water in 1604/1504, heating/water, garbage, and door/window/flooring/appliance issues | **Accurate**                                                                                         |
| 2   | Cost of a private room per month?             | ~$1,200/month; budgets ~$800–$1,500                                                                                          | "around $1,200 per month"                                                                                                         | **Partially accurate** — correct figure, but omitted the $800–$1,500 range present in the same chunk |
| 3   | Safe to walk at night?                        | Generally yes, but secluded; usual precautions                                                                               | "Yes... safe... as long as you are aware of your surroundings and don't display valuables"                                        | **Accurate**                                                                                         |
| 4   | Commute from Elmont by bus?                   | ~1 hour 14 minutes, heavy traffic                                                                                            | "about 1 hour and 14 minutes"                                                                                                     | **Accurate**                                                                                         |
| 5   | When is parking easy near campus?             | Before ~7:45 AM; free street parking near Reeves Ave                                                                         | "if they arrive before 7:45AM"                                                                                                    | **Accurate** (correct core fact; didn't mention Reeves Ave)                                          |

### Failure case (honest) — Question 2, partial accuracy

**What happened:** The expected answer has two parts: the typical price
(~$1,200) **and** the broader student budget range ($800–$1,500). Both sit in
the _same_ retrieved chunk. Retrieval was essentially perfect (distance 0.129,
correct document at rank 1), but the generated answer reported only "$1,200"
and dropped the range.

**Why it failed — tied to the pipeline:** this is a **generation-stage**
failure, not a retrieval one. With `temperature=0` and a "be concise"
instruction, the LLM compressed a two-fact sentence down to its single most
salient number and discarded the budget range. Because retrieval is provably
correct here, the fix belongs in generation: either prompt the model to report
_all_ figures present in the context, or post-process to surface numeric ranges.
It's a useful reminder that good retrieval does not guarantee complete
generation.

---

## Spec Reflection

**How the spec helped:** The chunking section of `planning.md` forced the
realization _before coding_ that the corpus is bimodal — one long report among
nine tiny reviews. That single decision ("short docs stay whole, only the long
report splits") is why retrieval returned clean, self-contained chunks on the
first try instead of fragments. Writing the spec first turned chunking from a
guess into a justified choice.

**How implementation diverged:** `planning.md` anticipated that facts split
across the Archer Ave chunk boundaries would be a real failure mode. In
practice, the 100-char overlap handled it — the "$12,500 penalty" fact spans a
boundary yet still answers correctly. So the predicted _retrieval_ failure
didn't materialize; the actual failure surfaced one stage later, in
_generation_ (the omitted budget range). I left the spec's prediction in place
and documented the divergence here rather than rewriting history.

---

## AI Usage

**Instance 1 — Chunking implementation.** I gave the AI the _Documents_ and
_Chunking Strategy_ sections of `planning.md` and asked it to implement
`ingest.py`. It produced a fixed-character splitter; I directed it to make the
splitter **sentence-boundary aware** and to keep documents shorter than the
target as a single chunk, because a naïve character split would have cut my
short reviews mid-sentence. I verified by printing chunks and confirming short
reviews stayed intact.

**Instance 2 — Grounding enforcement.** I asked the AI to wire retrieval to
Groq for generation. Its first version relied entirely on the system prompt for
source attribution (asking the model to cite sources in prose). I overrode this:
attribution is now appended **programmatically** from retrieval metadata so
citations can't be hallucinated or forgotten, and I added logic to **suppress
the source list on a refusal**, since listing documents that didn't support an
answer is misleading.

**Guardrail honored:** I did **not** have the AI write `planning.md` for me —
the spec's decisions (chunk size, overlap, top-k, eval questions) are my own,
which is why I can defend each one above.

---

## Demo Video

Video link: https://youtu.be/-dx_Kr3Sc1c
