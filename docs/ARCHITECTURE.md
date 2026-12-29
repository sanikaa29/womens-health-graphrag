# Architecture

This document describes how the system is built: the ingestion pipeline, the stores it fills, the
claim graph and its grading rules, the three answering pipelines, the evaluation, and the design
decisions behind them. The README covers setup and usage.

## Contents

1. [Data flow](#data-flow)
2. [Ingestion](#ingestion)
3. [Chunk store](#chunk-store)
4. [Claim extraction](#claim-extraction)
5. [Graph schema](#graph-schema)
6. [Concept normalization](#concept-normalization)
7. [Findings and evidence grading](#findings-and-evidence-grading)
8. [Pipelines](#pipelines)
9. [Agent](#agent)
10. [Evaluation](#evaluation)
11. [Operations](#operations)
12. [Design decisions](#design-decisions)

## Data flow

```
                        config/conditions.yaml (PubMed query per condition)
                                      |
   PubMed E-utilities ---- s01 search ---- s02 metadata ---- s03 PubTator3 entities
                                      |
                                s04 build store
                                      |
                 +--------------------+---------------------+
                 |                                          |
      SQLite chunk store                                    |
      papers, sentences, chunks,                            |
      entities, relations                                   |
                 |                                          |
       +---------+----------+                               |
       |                    |                               |
  s05 MedCPT article   s06 LLM claim extraction             |
  encoder              (results and conclusions only,       |
       |                quotes verified word for word)     |
       v                    |                               |
  Pinecone index       claims.jsonl + runs.jsonl            |
  (one namespace            |                               |
   per condition)           |  config/claim_corrections.yaml|
       |                    v                               |
       |              s07 build graph <---------------------+
       |              concept linking and merging,     (entities for linking,
       |              findings, stances, grades        MENTIONS edges)
       |                    |
       |                    v
       |                 Neo4j
       |                    |
       +---------+----------+
                 |
   question --> retrieval (MedCPT query encoder -> Pinecone top 50 -> chunk store
                 |          -> MedCPT cross-encoder -> best chunk per paper, top 8)
                 |
      +----------+-------------------+-----------------------------+
      |                              |                             |
  Vector RAG                     GraphRAG                       Agent RAG
  chunks -> LLM                  concept match -> findings      LangGraph: safety, classify,
                                 -> LLM (findings first,        plan, retrieve, graph_lookup,
                                 chunks as background)          route, synthesize
      |                              |                             |
      +----------+-------------------+-----------------------------+
                 |
        citation check against the sources -> answer, citations, sources, timings, usage
                 |
         FastAPI: POST /query/rag, /query/graphrag, /query/agent; GET /health
```

All three pipelines share one retriever, one LLM client and one set of models, so differences
in their answers come from how they use the evidence, not from what they can see.

## Ingestion

Each stage is a standalone module, `ingestion/sNN_<name>.py`, run with
`python -m ingestion.sNN_<name> --condition pcos`. Every stage caches raw API responses under
`data/cache/`, skips work that is already done, and can be rerun safely after an interruption.

| Stage | Input | Output | Notes |
|---|---|---|---|
| s01 search | PubMed query from `config/conditions.yaml` | 3,000 PMIDs | Selected in tiers: meta-analyses and systematic reviews, then randomized trials, then other research balanced by year. |
| s02 metadata | PMIDs | titles, abstracts, MeSH terms, publication types, year | Study type is derived from publication types and mapped to an evidence weight. |
| s03 entities | PMIDs | PubTator3 entity and relation annotations | Genes, chemicals, diseases and other types, with offsets. |
| s04 store | metadata and annotations | SQLite chunk store | Sentence splitting and chunking; see below. |
| s05 index | chunks | Pinecone vectors | MedCPT article encoder, 768 dimensions, dot product, one namespace per condition. An embedding manifest records the model revision. |
| s06 extract | sentences and entities | verified claims | LLM extraction; see [Claim extraction](#claim-extraction). |
| s07 graph | claims, entities, corrections | Neo4j graph | Normalization, findings, grades; see below. |

NCBI requests are kept under 10 per second with an API key. Gemini requests are spaced by a
process-wide rate limiter (`GEMINI_REQUESTS_PER_MINUTE`, default 14, below the free tier's 15).

## Chunk store

The chunk store (`backend/retrieval/chunk_store.py`) is a SQLite file per condition holding
papers, sentences, chunks, entities, relations and build information. It is the single source
of text for retrieval, extraction and the graph build.

- Abstracts are split into sentences, keeping the section label of structured abstracts
  (BACKGROUND, METHODS, RESULTS, CONCLUSIONS and their many variants).
- Chunks are at most 512 tokens and follow section and sentence boundaries, so a chunk never
  splits a sentence. The PCOS store holds 3,498 chunks for 3,000 papers.
- Each chunk keeps its paper's study type, year and evidence weight, which retrieval filters
  and answer prompts use.

Pinecone holds only vectors and identifiers. Chunk text is always read from the store, so the
store, not the index, defines what a citation can point to.

## Claim extraction

Stage s06 turns each abstract into structured claims (`backend/claims/`).

1. **Sentence selection.** For structured abstracts, only sentences from results and
   conclusions sections are sent; unstructured abstracts are sent whole. Each sentence carries
   an id such as `31087796:s7`.
2. **Structured output.** The LLM returns JSON that follows a schema derived from the pydantic
   claim model: sentence id, exact quote, claim type (`treatment_effect` or `association`),
   subject, comparator, outcome, population, direction, significance and effect size. The
   prompt is versioned (`backend/prompts/extract_claims_v2.md`).
3. **Verification.** A claim is kept only when its sentence id was sent and its quote appears
   word for word (after whitespace normalization) in that sentence, and its direction is valid
   for its type. Rejected claims are written with the reason.
4. **Entity linking.** Subject and outcome are linked to the paper's PubTator3 entities where
   the text supports it.
5. **Run records.** Each paper's outcome (ok or failed, with token counts and timing) is
   appended to a run file. Claims count only for papers with a finished run for the current
   model and prompt version, so a change of model or prompt never mixes outputs.

Directions are fixed per claim type: `improves`, `worsens` or `no_difference` for treatment
effects; `increased_risk`, `decreased_risk` or `no_association` for associations. An
association's direction follows the level of the measured outcome. Significance is true or
false only when the text states it or gives a p-value; otherwise it is null.

Extraction runs in tier order and resumes where it stopped. On a per-minute rate limit it waits
the delay Gemini returns and retries the same paper; on the daily quota it stops at once.

## Graph schema

The graph (`backend/graph/`) is rebuilt per condition by s07. A build fingerprint over the
claims, rules, overrides and corrections is stored on a `GraphBuild` node; an unchanged
fingerprint skips the load.

### Nodes

| Label | Key | Main properties |
|---|---|---|
| `Paper` | `pmid` | title, year, study type, evidence weight |
| `StudyType` | `name` | weight |
| `Concept` | `key` | name, type (entity, text or arm label), identifier, canonical key, aliases |
| `Claim` | `claim_id` (`<pmid>:c<n>`) | claim type, direction, significance, effect size, quote, section, finding key |
| `Finding` | `finding_id` (`<condition>:<finding key>`) | claim type, grade, agreement, weights and paper counts per direction, contested weight |
| `GraphBuild` | `condition` | fingerprint, build time |

### Relationships

| Relationship | From | To | Meaning |
|---|---|---|---|
| `IS_TYPE` | Paper | StudyType | the paper's study design |
| `MENTIONS` | Paper | Concept | a PubTator3 entity in the paper (Species, Chromosome and GenomicRegion excluded) |
| `MAKES_CLAIM` | Paper | Claim | the paper states the claim |
| `SUBJECT`, `OUTCOME`, `COMPARATOR` | Claim or Finding | Concept | the claim's or finding's concepts; a comparator only when it is active |
| `ABOUT` | Claim | Finding | the finding the claim belongs to |
| `STANCE` | Paper | Finding | the paper's single stance on the finding (+1, 0, -1 or mixed) and its weight |
| `SUPPORTS` | Claim | Claim | claims on the same finding with the same stance, in different papers |
| `CONTRADICTS` | Claim | Claim | claims on the same finding with different stances: `opposite` or `null_vs_effect` |

### Keys

- **Concept keys** are typed: `ent:<type>:<identifier>` for PubTator3 entities
  (`ent:Chemical:MESH:D008687` for metformin), `txt:<normalized text>` for text concepts, and
  `txt:<pmid>:<label>` for arm labels that only make sense inside one paper ("combination
  group"). Types are part of the key because PubTator3 identifiers repeat across types (Gene
  10 and Chromosome 10).
- **Finding keys** group claims that make the same statement:
  - treatment effects are directional and include an active comparator:
    `tx:<subject>><outcome>` or `tx:<subject>><outcome>|vs:<comparator>`;
  - associations are symmetric, so the two concept keys are sorted:
    `as:<first>|<second>`.

  An inactive comparator (placebo, sham, usual care, baseline, "no treatment" and similar,
  listed in `config/concept_normalization.yaml`) does not split a finding.

## Concept normalization

The same idea is written many ways across 3,000 abstracts. Normalization
(`backend/graph/normalize.py`, rules in `config/concept_normalization.yaml`) decides which
names are one concept.

- **Linking to entities.** A claim's subject or outcome links to a PubTator3 entity of the same
  paper when the mention covers it. A gene stands for the text only when nothing but filler
  words follows its mention: "insulin levels" is insulin, but "insulin sensitivity" and
  "insulin sensitizers" are their own concepts. Mentions after "non" do not count.
- **Combinations and arm labels.** A combination of treatments ("metformin plus oral
  contraceptives") is its own text concept rather than one of its drugs. A generic arm label
  is scoped to its paper.
- **Merging.** Concepts merge when their names have the same content words (lowercase,
  singular, filler words removed), or when one abbreviates the other and their MedCPT query
  embeddings reach a cosine similarity of 0.85 ("LDL" and "low-density lipoprotein"). Groups
  join only when no pair across them clashes, so merging never chains insulin into insulin
  resistance, and never joins two different PubTator3 entities.
- **Reviewed overrides.** `config/concept_overrides.yaml` holds reviewed merges and
  separations. A pair cannot be both merged and separated.
- **Reviewed claim corrections.** `config/claim_corrections.yaml` drops claims that are not
  findings and corrects fields of claims that were extracted wrongly, each with the quote that
  justifies it. Corrections are applied at build time and listed in the build summary; the
  extracted claims themselves are never edited.

## Findings and evidence grading

A finding is the set of claims that share a finding key. Grading
(`backend/graph/grading.py`, rules in `config/evidence_grading.yaml`) turns the claims into one
grade.

1. **One stance per paper.** Each paper's claims on a finding collapse to one stance: the
   polarity they share (+1, 0 or -1), or mixed when they disagree, as when a paper reports an
   effect in one subgroup and none in another. A paper is never counted twice.
2. **Weight.** The stance counts with the paper's study-type weight
   (`config/evidence_weights.yaml`: meta-analysis and systematic review 1.0, randomized trial
   0.8, observational and cohort 0.5, case-control 0.4, review 0.3, case report 0.1, other
   0.3), times 1.25 when the paper states whether the result was significant.
3. **Agreement.** Agreement is the leading direction's share of the total weight. A mixed
   paper adds nothing to any direction and counts at half its weight in the total, so it
   dilutes agreement without counting as a full opposing paper.
4. **Grade.**
   - **Conflicting** when agreement is below 0.75;
   - **High** when the leading direction has weight 2.0 or more from at least two papers;
   - **Moderate** when it has weight 1.0 or more;
   - **Low** otherwise.

   High needs two papers, so no single study reaches it: two significant randomized trials do,
   as does a meta-analysis with a trial.

The representative claim of a paper on a finding is the one from a results section, with
significance stated, with an effect size, earliest in the abstract.

## Pipelines

All pipelines return the same response model (`backend/pipelines/schemas.py`): answer,
citations, sources, warnings, timings, token usage, prompt version and model names, plus
pipeline-specific fields.

### Retrieval (shared)

1. The question is embedded with the MedCPT query encoder.
2. Pinecone returns the top 50 chunks, with optional year and study-type filters.
3. The MedCPT cross-encoder re-scores each (question, title and chunk) pair.
4. The best chunk per paper is kept, and the top 8 are returned.
5. Chunks scoring below `RETRIEVAL_MIN_SCORE` (2.0, a cross-encoder logit) are marked low
   relevance. With fewer than two papers above it, retrieval is insufficient.

### Vector RAG (`POST /query/rag`)

The passing chunks go to the LLM with `backend/prompts/answer_v1.md`, which asks for a short
plain-language answer citing PubMed IDs. When retrieval is insufficient, the pipeline abstains
without calling the LLM.

### GraphRAG (`POST /query/graphrag`)

1. The same retrieval runs; its papers become seeds.
2. Question words are matched to concept names and aliases (`config/question_matching.yaml`
   ignores generic words such as "effective" or "rate" and very short text names). Three
   sources of extra names: joined spellings ("pre-eclampsia" also matches "preeclampsia"),
   PubTator mention texts of Disease, Chemical and Gene concepts (at least 4 characters, at
   least 3 papers, unique to one concept, and tagged in at least half of the papers whose
   title or abstract contains the text), and a list of 15 synonyms such as "high blood
   pressure" for Hypertension. `MATCH_NAME_VARIANTS=false` turns all three off.
3. Neo4j returns candidate findings that touch a matched concept or include a seed paper.
4. Candidates are scored: one point per matched end concept (half for a partial match or the
   condition itself), half a point for a matched active comparator, a bonus for seed papers,
   and a small bonus that grows with the number of papers. Findings that link two matched
   concepts rank first. Two kinds are left out: a finding whose comparator is its own subject,
   and one whose only matched concept is the condition, since nearly every finding involves
   the condition.
5. The top 5 findings go to the LLM with `backend/prompts/answer_graph_v1.md`: grade,
   agreement, and each paper's stance, study type, year and exact quote, followed by 5 chunks
   as background. The answer must state each grade as given and name both sides when papers
   disagree.
6. The response includes the findings and a subgraph of findings, concepts and papers.

GraphRAG abstains when retrieval is insufficient and no finding matched.

### Citation check (all pipelines)

Every `[PMID:n]` in an answer is checked against the sources the pipeline actually used.
Citations to any other PMID are removed, and factual sentences without a citation are reported
as warnings. Truncated answers (the provider's token limit) are flagged.

A second, rule-based check (`backend/pipelines/citations.py`, `CITATION_VERIFIER=warn`) reads
each cited sentence against the text of the papers it cites: their retrieved chunks and titles,
and for graph answers the quotes, concept names, grade and agreement of their findings. It adds
a warning when a number in the sentence (a decimal, or an integer of two or more digits other
than a year) appears in none of them, or when fewer than a quarter of the sentence's content
words do. It never changes the answer and makes no LLM call.

### Abstention retry (all pipelines)

When the answer model replies that the sources do not answer the question although the
evidence is strong, it is asked once more with `backend/prompts/abstention_retry_v1.md`, and the
answer carries a warning saying so. Evidence is strong when three sources score at least 2.0
above the relevance threshold, or, on the graph route, when a finding backed by two or more
papers links two concepts of the question. A second abstention stands.
`ABSTENTION_GUARD=false` turns the retry off.

## Agent

The agent (`backend/pipelines/agent_rag.py`) is a LangGraph state graph with seven steps.
Routing is rule-based, with every pattern and threshold in `config/agent.yaml`, and adds no LLM
call: the only call is the final answer. Each step records its decision, the reason and its
time in `agent_trace`.

| Step | What it does |
|---|---|
| 1. `safety` | Questions about the asker's own symptoms, diagnosis, treatment or doses ("should I", "my", "am I") get a fixed response that points to a health professional. No retrieval, no LLM call. |
| 2. `classify` | Labels the question comparison, risk, fact or open, by ordered patterns. |
| 3. `plan` | A comparison ("letrozole versus clomiphene for ovulation") is split into one query per option, each with the shared context. Other questions are one query. |
| 4. `retrieve` | Runs the shared retrieval for each query and merges the results to the best chunk per paper. |
| 5. `graph_lookup` | Concept matching and finding selection as in GraphRAG. Skipped when Neo4j is down. |
| 6. `route` | Chooses graph, vector or abstain (rules below). |
| 7. `synthesize` | Answers with the graph or vector prompt, retries once if the model abstains on strong evidence, then runs the citation checks. |

A selected finding counts for routing when at least two of its subject, outcome and comparator
are concepts of the question (the condition included), and at least one of those is named in
full and is not the condition. A finding about "bisphenol A -> hyperandrogenism" therefore does
not count for a question about how hyperandrogenism is measured. Then:

- **graph** when a counted finding compares the two options of a comparison head to head, is
  backed by at least two papers, or is Conflicting;
- **abstain** when retrieval is insufficient and no finding counts;
- **vector** otherwise.

When the graph is unavailable, the agent answers on the vector route, or abstains if
retrieval is insufficient. Router accuracy is checked without the LLM on 20 development
questions, 30 further development questions in `dev_router.jsonl`, and 30 held-out questions.

## Evaluation

The evaluation (`backend/evaluation/`) compares the three pipelines on one question set with a
local judge.

### Question set

40 questions in `backend/evaluation/datasets/eval_questions.jsonl`: 10 fact, 10 comparison,
10 contested, 5 multi-hop and 5 unanswerable. Each answerable question has a reference answer
with PMID citations and the key PMIDs; contested questions list the PMIDs on each side. 31
questions were written from vector search alone, without looking at the graph, and 9 were drawn
from graph findings, so the set does not favour the graph. A review gate refuses to run on
questions not marked reviewed, unless a pilot flag is given.

Agent changes are tuned on a separate development set, never on these 40 questions:
`dev_questions.jsonl` (25 questions built from graph findings, with the findings' papers as the
relevant papers and, for contested questions, the papers on each side) and `dev_router.jsonl`
(30 routing questions). `scripts.dev_eval` reports router accuracy, recall@8 and reciprocal rank
of the relevant papers in retrieval (no LLM), and, with `--answers`, abstentions, both-sides
citation on contested questions and citation-check warnings.

### Metrics

| Metric | Source | What it measures |
|---|---|---|
| Faithfulness | Ragas | share of the answer's statements supported by its contexts |
| Context precision | Ragas | whether the useful contexts rank first |
| Context recall | Ragas | share of the reference answer covered by the contexts |
| Response relevancy | Ragas | similarity of questions generated from the answer to the real question; reported both as standard (0 when the answer is judged noncommittal) and without that penalty |
| Answer correctness | Ragas | agreement with the reference answer; an abstention on an answerable question scores 0 |
| Citation precision | project | share of citations whose paper supports the clause the citation is attached to |
| Grade fidelity | project | share of stated grades that match the grade of the finding the sentence cites |
| Contradiction recall | project | share of contested questions whose answer cites both sides |
| Abstention | project | abstention rate on unanswerable and on answerable questions |

Citation precision judges each cited paper against its own clause (the text since the
previous citation group), with the paper's study type and year, so a compound sentence citing
two papers for two claims is judged fairly. Sentences that only report a graph grade are left
out of citation precision and checked by grade fidelity instead.

### Judge and stages

- **Judge.** qwen3:8b through Ollama, thinking off, temperature 0, with a 12,288-token context.
  A guard stops scoring if a prompt would not fit or Ollama truncates it, and if Ollama stops
  answering. Every raw judge output is kept with the scores.
- **Stage A** (`make eval-generate`) runs the pipelines with Neo4j and the answer LLM and
  writes `generation.json`. It also records the answer model, prompt versions, retriever model
  revisions, the graph fingerprint and config hashes.
- **Stage B** (`make eval-score`) loads only the judge and the MedCPT query encoder, with Neo4j
  stopped. Scores are cached per answer, reference answer, judge and metrics version, so
  scoring resumes after an interruption, and a change of metric logic or of a reference
  rescores the answers it affects.
- **Report.** `summary.md` (by pipeline, by question type, by source, router accuracy, method
  notes), `summary.json` with the same numbers for the frontend, `per_question.csv`, and
  `judge_samples.csv` for hand-labelling judge verdicts (15 the judge called supported and 5 not
  supported, picked by a hash of each statement so rescoring does not reshuffle them).
  `run_eval --report-only` rewrites the report from cached scores without the judge, and stops
  if any score is missing.

### Data quality checks

- `scripts/eval_review.py` checks each reference sentence against its cited abstract.
- `scripts/claim_audit.py` samples 100 extracted claims (fixed seed), asks the judge whether
  each direction and significance match the quote, lists flagged claims first, and adds a
  fixed sample of agreed claims for hand checking.

## Operations

- **Configuration** is read from `.env` through `backend/config.py`; `.env.example` lists every
  setting. Secrets are never logged or included in error messages.
- **API** (`backend/main.py`): FastAPI, with models loaded once at startup. Every response
  carries an `X-Trace-Id` header. If Neo4j is down, `/query/graphrag` returns 503,
  `/query/rag` keeps working, `/query/agent` answers on the vector route, and `/health` reports
  degraded.
- **LLM client** (`backend/llm.py`): Gemini or Ollama, temperature 0, JSON-schema output for
  extraction, retries for transient errors, a shared rate limiter for Gemini, and quota errors
  classified by the quota Gemini names.
- **Tracing** (`backend/tracing.py`): optional LangSmith tracing of API queries, off by default
  and always off during evaluation.
- **CI** (`.github/workflows/ci.yml`): lint and tests on pushes and pull requests to main, with
  CPU-only torch. Tests that call real services are marked `integration` and skipped.

## Design decisions

**MedCPT for embeddings and re-ranking.** MedCPT was trained on PubMed search logs, with
separate query and article encoders and a matching cross-encoder. General-purpose embedding
models rank biomedical abstracts less well, and the cross-encoder corrects the bi-encoder's
ordering at a cost of about two seconds per question on a laptop.

**Best chunk per paper.** Keeping one chunk per paper makes the 8 sources 8 different studies,
which matters more for evidence synthesis than several chunks of one abstract.

**Abstain before calling the LLM.** When fewer than two papers pass the relevance threshold, the
pipelines say the indexed research is insufficient without an LLM call. This saves cost and
removes the most common source of unsupported answers.

**Claims with verified quotes.** An LLM can misstate a finding; it is much harder for it to
invent a sentence that appears verbatim in the abstract. Requiring the quote to match the cited
sentence word for word rejects fabricated or paraphrased claims mechanically, and every graph
fact traces back to a sentence a reader can check.

**Typed entity keys and the gene rule.** PubTator3 tags most mentions of insulin as the INS
gene. Linking every such mention to one concept merged insulin levels with insulin
sensitivity, insulin sensitizers and sensitivity indices, which move in opposite directions.
A gene now stands only when nothing but filler words follows it.

**Reviewed corrections in configuration, not edits to data.** Extraction output is never
changed by hand. Overrides and corrections live in YAML with a reason, are applied at build
time, enter the build fingerprint, and appear in the build summary, so every change to the
graph is visible and reversible.

**One stance per paper, weighted by design.** Counting claims would let one abstract that
repeats its result in the conclusion outweigh a second study. Collapsing to one stance per
paper, weighted by study design and stated significance, makes the grade a statement about
studies, not sentences.

**Conflicting as a grade.** Disagreement is information. A finding where less than 75% of the
weight agrees is graded Conflicting, and the graph prompt requires both sides to be named,
instead of averaging them into a weak positive.

**Rule-based routing.** The agent routes with patterns and thresholds rather than an LLM. Routing
is deterministic, explainable step by step, free, and adds no latency; the only LLM call is the
answer. The cost is coverage: unusual phrasings fall through to the vector route, which is a
safe default. Router accuracy is measured on held-out questions so the rules are not tuned only
to the development set.

**One retriever for all pipelines.** The graph and agent pipelines reuse the vector pipeline's
retriever, models and LLM client. The comparison then isolates what the graph adds.

**A local judge.** Scoring several thousand judge calls with a hosted model would exceed the
free tier and make results depend on a model that can change. A local model is free,
repeatable and private, at the cost of speed and judging quality; its verdicts are kept and
sampled for hand labelling so its agreement with a human can be measured.

**Two-stage evaluation.** On a 16 GB machine the pipelines (MedCPT models, Neo4j) and the judge
do not fit in memory together without heavy swapping. Generation and scoring run as separate
stages with a file between them, and scoring resumes from its cache.

**Free-tier limits as a design input.** The Gemini free tier allows 15 requests a minute and
500 a day. Extraction resumes across days in tier order, so the strongest evidence is extracted
first; calls are spaced below the per-minute limit; and the daily quota stops a run cleanly
instead of failing every remaining paper.
