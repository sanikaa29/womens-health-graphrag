# Women's Health GraphRAG

A research assistant that answers questions about polycystic ovary syndrome (PCOS) from 3,000 PubMed papers. It weights evidence by study design and grades every finding. It also compares three retrieval approaches on the same corpus and measures the difference.

Components:

- Vector RAG: MedCPT embeddings in Pinecone, with cross-encoder re-ranking
- Claim-level evidence graph in Neo4j, with graded findings and contradiction links
- Agent pipeline routed by LangGraph, choosing graph, vector or no answer per question
- Evaluation with Ragas plus custom citation, grade and contradiction checks
- Query tracing in LangSmith (optional)
- React web interface: answers side by side, agent trace, findings graph and evaluation results, with a sample mode that needs no services

This is a research tool, not medical advice.

## Why this project

Medical literature often disagrees with itself. A small observational study and a meta-analysis can point in opposite directions. Plain retrieval-augmented generation hides this in two ways:

- It retrieves text chunks by similarity, so the answer reflects whichever papers ranked highest, not the balance of the evidence.
- It does not show study quality, so a case report and a meta-analysis carry the same weight in the answer.

This project tries three approaches on one corpus:

1. **Vector RAG:** retrieve and re-rank abstract chunks, then answer with checked PubMed citations.
2. **GraphRAG:** extract verified claims from each abstract and group them into findings. Grade each finding by the study designs behind it. Answer from the findings, stating the grades and both sides of any disagreement.
3. **Agent RAG:** decide per question whether the graph, vector search or neither should answer, using rules, with a step-by-step trace of the decision.

## What is implemented

| Phase | Capability | Key endpoints and commands |
|---|---|---|
| 0 | Project setup, configuration, service checks, Neo4j in Docker | `make setup`, `make check`, `make neo4j-up` |
| 1 | PubMed ingestion: search, metadata, PubTator3 annotations, chunk store | `make ingest` |
| 2 | Vector RAG with MedCPT, Pinecone, re-ranking and citation checks | `make index`, `POST /query/rag` |
| 3 | Claim extraction, evidence graph with grades, GraphRAG | `python -m ingestion.s06_extract_claims`, `make graph`, `POST /query/graphrag` |
| 4 | Agent pipeline with rule-based routing and traces | `POST /query/agent`, `python -m scripts.router_check` |
| 5 | Evaluation: Ragas and custom metrics, bootstrap intervals, judge check | `make eval-generate`, `make eval-score` |
| 6 | Web interface: query, agent trace, graph and evaluation pages; live and sample mode | `make frontend`, `GET /evaluations` |
| later | More women's health conditions (planned) | – |

## Tech stack

- **Python 3.12, FastAPI, pydantic:** API and data models
- **PubMed E-utilities:** paper search and metadata
- **PubTator3:** biomedical entity and relation annotations
- **SQLite:** chunk store (papers, sentences, chunks, entities)
- **MedCPT:** query encoder, article encoder (768 dimensions, dot product) and cross-encoder
- **Pinecone:** vector index, one namespace per condition
- **Neo4j 5:** claim and finding graph
- **LangGraph:** agent state graph
- **Gemini API or Ollama:** answer generation and claim extraction
- **Ragas, local Ollama judge:** evaluation
- **LangSmith:** optional tracing
- **React, Vite, TypeScript, Cytoscape.js:** web interface
- **pytest, ruff, Vitest, ESLint:** tests, lint and format

## System overview

```mermaid
flowchart LR
    subgraph Ingestion
        S1[s01 search] --> S2[s02 metadata] --> S3[s03 entities] --> S4[s04 chunk store]
        S4 --> S5[s05 embed and index]
        S4 --> S6[s06 extract claims] --> S7[s07 build graph]
    end
    S4 --> DB[(SQLite chunk store)]
    S5 --> PC[(Pinecone)]
    S7 --> NEO[(Neo4j)]
    DB --> V[Vector RAG]
    PC --> V
    DB --> G[GraphRAG]
    PC --> G
    NEO --> G
    V --> A[Agent RAG]
    G --> A
    V --> API[FastAPI]
    G --> API
    A --> API
    API --> UI[React UI]
```

```mermaid
flowchart LR
    Q[question] --> safety
    safety -->|personal medical request| fixed[fixed response]
    safety --> classify --> plan --> retrieve --> graph_lookup --> route
    route -->|graph| synthesize
    route -->|vector| synthesize
    route -->|abstain| none[insufficient evidence]
    synthesize --> answer[answer, citations, trace]
```

## How it works

Ingestion runs once per condition. Each step caches raw API responses in `data/cache/`, skips finished work and can be rerun.

1. **s01 search PubMed:** select 3,000 PMIDs (2015 to 2026, English, with abstracts) by study-design tier: meta-analyses and systematic reviews first, then randomized controlled trials, then other research balanced by year.
2. **s02 fetch metadata:** titles, abstracts, MeSH terms, publication types and a study type with its evidence weight.
3. **s03 fetch entities:** PubTator3 entity and relation annotations.
4. **s04 build store:** split sentences, chunk by section and sentence into chunks of at most 512 tokens, write to SQLite.
5. **s05 embed and index:** MedCPT article encoder into a Pinecone namespace.
6. **s06 extract claims:** an LLM reads the results and conclusions and returns structured claims. A claim is kept only if its quote appears word for word in the cited sentence.
7. **s07 build graph:** link and merge concepts, group claims into findings, record each paper's stance, add claim links, compute grades, write to Neo4j.

Graph schema:

- **Nodes:** `Paper`, `StudyType`, `Concept`, `Claim`, `Finding`, `GraphBuild` (build fingerprint)
- **Relationships:**
  - `IS_TYPE` (Paper → StudyType)
  - `MENTIONS` (Paper → Concept)
  - `MAKES_CLAIM` (Paper → Claim)
  - `SUBJECT`, `OUTCOME`, `COMPARATOR` (Claim or Finding → Concept)
  - `ABOUT` (Claim → Finding)
  - `STANCE` (Paper → Finding, with stance, weight and significance)
  - `SUPPORTS` (Claim → Claim, same stance on a finding)
  - `CONTRADICTS` (Claim → Claim, `opposite` or `null_vs_effect`)

Corpus status:

- 3,000 papers, 3,498 chunks; 388 papers span more than one chunk
- Claim extraction complete for all 3,000 papers: 14,170 claims kept, 696 rejected
- 11,336 findings; 709 backed by two or more papers: High 338, Moderate 100, Low 41, Conflicting 230

## Evidence grading

Each paper takes one stance on a finding: positive, no effect, negative or mixed. Its weight comes from the study design (`config/evidence_weights.yaml`), plus a bonus when the paper states significance.

| Study type | Weight |
|---|---|
| Meta-Analysis, Systematic Review | 1.0 |
| Randomized Controlled Trial | 0.8 |
| Observational Study, Cohort Studies | 0.5 |
| Case-Control Studies | 0.4 |
| Review, any other type | 0.3 |
| Case Reports | 0.1 |

Grades (`config/evidence_grading.yaml`):

- **Conflicting:** less than 75% of the weight agrees on one direction
- **High:** weight of at least 2.0 behind the leading direction, from at least 2 papers
- **Moderate:** weight of at least 1.0
- **Low:** anything less

Contradiction detection:

- Claims on the same finding with opposite stances are linked as `CONTRADICTS` with kind `opposite`.
- A claim of no effect against a claim of an effect is linked with kind `null_vs_effect`.
- Answers from the graph must name both sides of a Conflicting finding.

Quote verification:

- Each extracted claim carries an exact quote and the sentence it comes from.
- Claims whose quote is not found word for word in that sentence are rejected and logged with the reason.
- `scripts.claim_audit` samples 100 kept claims (fixed seed) and asks the judge whether each direction and significance match the quote, with a further sample for hand checking.

## Query modes

All three query endpoints take the same body: `question`, plus `condition` (default `pcos`), `top_n` (1 to 20, default 8) and `filters` (`year_from`, `year_to`, `study_types`). Every response carries an `X-Trace-Id` header.

### POST /query/rag

Vector retrieval, re-ranking, then an answer with checked citations.

- `answer`, `citations` (PMID, title, year, study type, journal, URL)
- `sources` (rank, vector score, re-rank score, evidence weight, low-relevance flag)
- `insufficient_evidence`, `warnings`, `timings`, `usage`, `prompt_version`, `models`

### POST /query/graphrag

Concept matching against the graph, top findings first, re-ranked chunks as background.

- Everything in the vector response
- `findings` (subject, outcome, comparator, grade, agreement, direction, and supporting, contradicting and mixed papers with their quotes)
- `graph` (nodes and edges of the findings subgraph)

### POST /query/agent

Rule-based routing between the graph, vector search and abstention.

- The fields of the chosen route's response
- `route` (`graph`, `vector`, `abstain` or `safety`)
- `agent_trace` (per step: node, decision, reason, time)

### GET /health

Reports the chunk store, Pinecone, models and Neo4j. The status is `ok`, `degraded` (graph unavailable) or `unavailable` (vector pipeline cannot answer).

### GET /evaluations

Lists the evaluation runs under `results/` that have a `summary.json`, newest first.

### GET /evaluations/{run}

Returns a run's summary and its per-question rows. Only folders directly under `results/` can be read.

## Agent pipeline

1. **safety:** questions about the asker's own symptoms, diagnosis, treatment or doses get a fixed response pointing to a health professional. No retrieval and no LLM call.
2. **classify:** comparison, risk, fact or open, by pattern.
3. **plan:** "A versus B for C" becomes one query per option with the shared context; otherwise the question itself.
4. **retrieve:** vector retrieval per query, merged to the best chunk per paper.
5. **graph_lookup:** concept matching and finding selection as in GraphRAG. Skipped when Neo4j is down.
6. **route:**
   - graph: a finding links two concepts of the question and has at least 2 papers, is Conflicting, or answers the comparison head to head
   - vector: otherwise
   - abstain: retrieval is insufficient and no finding matches
7. **synthesize:** the graph or vector prompt, then the citation check. This is the only LLM call.

Routing patterns and thresholds live in `config/agent.yaml`.

Why route at all:

- The graph answers comparisons and contested questions well but adds unrelated findings to simple fact questions.
- Vector search covers questions with no matching finding, such as definitions and methods.
- Routing by rules adds no LLM call and no cost, and every decision is visible in the trace.
- A personal medical request should not reach retrieval at all.

## Evaluation and results

Method:

- 40 questions with reviewed reference answers: 10 fact, 10 comparison, 10 contested, 5 multi-hop, 5 that the corpus cannot answer.
- Answers from `gemini-3.5-flash-lite`. Scored by a local `qwen3:8b` judge with Ragas 0.4.4, plus project checks for citations, grades and contradictions.
- Two stages: generation (all pipelines, cached answers), then scoring (local judge only).
- Intervals are 95% percentile bootstrap intervals over questions: 1,000 resamples, fixed seed.
- Counts in brackets are the answers each metric applies to. Ragas metrics skip abstentions; an abstention on an answerable question scores 0 for answer correctness.

Results:

| Metric | Vector | GraphRAG | Agent |
|---|---|---|---|
| Faithfulness | 0.97 [0.94, 1.00] (32) | 0.94 [0.90, 0.97] (33) | 0.96 [0.94, 0.98] (32) |
| Context precision | 0.94 [0.90, 0.97] (32) | 0.72 [0.64, 0.80] (33) | 0.82 [0.76, 0.88] (32) |
| Context recall | 0.92 [0.83, 0.98] (32) | 0.93 [0.87, 0.98] (33) | 0.96 [0.92, 0.99] (32) |
| Response relevancy | 0.82 [0.71, 0.90] (32) | 0.87 [0.83, 0.90] (33) | 0.84 [0.77, 0.89] (32) |
| Relevancy, no noncommittal penalty | 0.91 [0.89, 0.92] (32) | 0.87 [0.83, 0.90] (33) | 0.87 [0.84, 0.89] (32) |
| Answer correctness | 0.64 [0.56, 0.70] (35) | 0.61 [0.55, 0.67] (35) | 0.58 [0.50, 0.65] (35) |
| Citation precision | 0.94 [0.91, 0.97] (32) | 0.90 [0.85, 0.94] (33) | 0.90 [0.86, 0.94] (32) |

Paired differences against vector on the same questions:

- **Context precision is lower** for GraphRAG (-0.19 [-0.26, -0.11]) and the agent (-0.12 [-0.19, -0.07]). Graph findings add related evidence that the reference answer does not need.
- **Relevancy without the noncommittal penalty is slightly lower** for both (-0.04). For GraphRAG the interval only just excludes 0.
- **Answer correctness, faithfulness, context recall and citation precision** show no clear difference: every paired interval includes 0.

Contradiction recall (both sides of a disagreement cited, 10 contested questions):

- Agent 9/10, GraphRAG 6/10, vector 5/10
- The agent's lead over vector (+0.40 [0.00, +0.78]) is suggestive, not significant.

Grade fidelity:

- Every grade stated in an answer matched the graph's grade for that finding: GraphRAG 55/55, agent 43/43.

Abstention:

- All three pipelines abstained on all 5 unanswerable questions.
- On the 35 answerable questions they abstained 3 times (vector), 2 (GraphRAG) and 3 (agent).

Router accuracy:

- The agent chose the expected route for 25 of 30 held-out questions.

Latency per answer:

- Median 5.7 s (vector), 5.2 s (GraphRAG), 5.5 s (agent)
- 95th percentile 12.3 s, 9.7 s, 8.9 s

Judge validation:

- 20 faithfulness verdicts were labelled by hand: 15 the judge called supported and 5 it called not supported.
- The labels agreed with 14 of the 15 supported verdicts and 0 of the 5 not supported.
- Weighted by how often each verdict occurs in the run (760 supported, 32 not), agreement is about 90%.
- The not-supported verdicts were unreliable. The judge required a claim to be the only finding in the context, and did not link statements about a grade to the lines stating that grade.
- Weighted, about 94% of statements are supported by the hand labels against the judge's 96%, so faithfulness is likely overstated by about 0.02.
- Twenty labels leave wide bounds on all of these figures.

Known limitations:

- **Generation variance:** answers from identical inputs can differ. On 17 pairs where the agent and GraphRAG had the same findings, sources and prompt, answer correctness differed by 0.10 on average. The intervals cover the choice of questions, not this variation.
- **Abstentions with good sources:** GraphRAG, the agent and vector each abstained once although the key papers were among the retrieved sources.
- **Router misses:** three misses (type 2 diabetes, endometrial cancer, preeclampsia) come from matching question words to concept names. The graph holds these findings under Diabetes Mellitus Type 2, Endometrial Neoplasms and Pre-Eclampsia.
- **Answer correctness:** true statements missing from the reference count as errors. This costs the graph-based answers most, because they report more findings.
- **Judge:** its not-supported verdicts are unreliable (see above).
- **One chunk per paper:** retrieval keeps the best chunk of each paper, and 388 abstracts span more than one chunk, so a conclusion can be missing from the context.

## Observability

- Every response carries a trace id, also returned as the `X-Trace-Id` header.
- Responses include `timings` (retrieval, graph, generation, total) and `usage` (tokens, cost from configured prices).
- The agent's `agent_trace` records each step's decision, reason and time, including the retrieval timing breakdown and Pinecone retries.
- With LangSmith on, each query becomes one trace:
  - tagged with pipeline, route and trace id
  - containing the agent's LangGraph nodes and each Gemini call (prompt, answer, token counts, model)
- API keys and other settings are never sent. Evaluation runs always turn tracing off.

Optional LangSmith settings in `.env` (tracing is off by default; set `LANGSMITH_TRACING=true` and a key to turn it on):

```bash
LANGSMITH_TRACING=
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=
```

## Project structure

```
.
├── backend/
│   ├── main.py            FastAPI app and endpoints
│   ├── config.py          settings from .env and YAML loaders
│   ├── llm.py             Gemini and Ollama clients
│   ├── tracing.py         LangSmith tracing
│   ├── retrieval/         encoders, Pinecone search, re-ranking, chunk store
│   ├── claims/            claim extraction, selection and concept linking
│   ├── graph/             Neo4j schema, loader, findings, grading, queries
│   ├── pipelines/         vector, graph and agent pipelines
│   ├── prompts/           versioned answer, extraction and judge prompts
│   └── evaluation/        question set, Ragas scoring, judge, bootstrap, report
├── config/                conditions, evidence weights, grading, agent rules, concept overrides
├── docs/ARCHITECTURE.md   full design: schema, grading, routing, evaluation
├── frontend/              React web interface and its sample snapshot
├── ingestion/             pipeline steps s01 to s07
├── scripts/               command-line tools (search, ask, compare, router check, audits)
├── tests/                 pytest suite
├── data/                  raw, cache and processed data (not tracked)
├── results/               evaluation runs (not tracked)
├── docker-compose.yml     Neo4j
└── Makefile
```

## Running locally

To try only the web interface, no services or keys are needed: with Node 24, run `VITE_DATA_MODE=sample make frontend` and open http://localhost:5173 (see [Web interface](#web-interface)).

Requirements for the full system: Python 3.12 with uv, Docker, a Pinecone API key, a Gemini API key or Ollama, and an NCBI API key with a contact email.

1. Configure. All settings live in `.env`; `.env.example` lists each one with its default.

   ```bash
   cp .env.example .env
   ```

2. Install and start Neo4j.

   ```bash
   make setup
   make neo4j-up
   make check
   ```

3. Ingest and index (s01 to s05).

   ```bash
   make ingest
   make index
   ```

4. Extract claims and build the graph (s06, s07). Extraction stops when the provider's quota runs out and resumes from the next unfinished paper.

   ```bash
   .venv/bin/python -m ingestion.s06_extract_claims --condition pcos --order tier
   make graph
   ```

5. Serve the API on http://localhost:8000.

   ```bash
   make api
   ```

6. Ask a question.

   ```bash
   curl -X POST http://localhost:8000/query/agent \
     -H "Content-Type: application/json" \
     -d '{"question": "Is metformin as effective as oral contraceptives for hirsutism?"}'
   ```

Notes:

- `make check` reports each service as PASS, FAIL or SKIP.
- The first `make index` downloads the MedCPT encoders. The cross-encoder can be fetched with `hf download ncbi/MedCPT-Cross-Encoder`. At query time models load from the local cache only.
- `make graph` skips the rebuild when claims and rules are unchanged; `make graph ARGS=--force` rebuilds anyway.
- If Neo4j is down, `/query/graphrag` returns 503, `/query/rag` keeps working and `/query/agent` answers on the vector route.

### Web interface

The web interface lives in `frontend/` (React, Vite and TypeScript) and needs Node 24.

```bash
make frontend           # install on first run, then serve http://localhost:5173
make frontend-test      # lint, format check, type check and tests
make frontend-samples   # regenerate the sample snapshot
```

- Query page: one question to all three pipelines, answers side by side, with citations linked to PubMed, warnings, timings and, for GraphRAG and the agent, the graded findings with their supporting, contradicting and mixed papers.
- Agent trace page: the agent's seven steps as a timeline, each with its decision, reason and time.
- Graph page: the answer's findings, concepts and papers drawn with Cytoscape.js; edges from papers are coloured by how the paper bears on the finding, and clicking a node shows its details.
- Evaluation page: a run's metric tables from its `summary.json` and the per-question scores from `per_question.csv`, filterable by pipeline and question type.
- The dev server proxies `/api` to the backend on port 8000; `BACKEND_URL` overrides it.
- Live mode: the interface calls the API.
- Sample mode: when the backend does not answer its health check, the interface reads the committed snapshot in `frontend/public/sample/`: cached answers to 8 evaluation questions from all three pipelines, and the newest evaluation run.
- `make frontend-samples` regenerates the snapshot from the local answer cache and `results/`. Source chunk text is left out; findings keep their one-sentence quotes. `ARGS="--ids all"` exports every cached question.
- The header toggle switches between live and sample data; `VITE_DATA_MODE=sample` starts in sample mode.

## Pipeline and evaluation commands

Make targets:

| Command | What it does |
|---|---|
| `make setup` | virtual environment and dependencies |
| `make check` | check every external service |
| `make neo4j-up`, `make neo4j-down` | start or stop Neo4j |
| `make ingest` | s01 to s04 (also `ingest-search`, `ingest-metadata`, `ingest-entities`, `ingest-store`) |
| `make index` | s05: embed and index in Pinecone |
| `make graph` | s07: build the graph in Neo4j |
| `make api` | serve the API |
| `make eval-generate` | evaluation stage A: answer the questions with each pipeline |
| `make ollama-restart` | apply the judge's Ollama settings and restart Ollama |
| `make eval-score` | evaluation stage B: score cached answers with the local judge |
| `make eval` | both stages in one run |
| `make lint`, `make format`, `make test` | ruff and pytest |
| `make frontend` | serve the web interface |
| `make frontend-test` | frontend lint, format check, type check and tests |
| `make frontend-samples` | regenerate the sample snapshot |

Scripts:

```bash
.venv/bin/python -m scripts.search "Is PCOS associated with depression?"    # ranked sources only
.venv/bin/python -m scripts.ask "Is PCOS associated with depression?"       # vector answer
.venv/bin/python -m scripts.compare "Is PCOS associated with depression?"   # all three pipelines
.venv/bin/python -m scripts.router_check                                     # agent routes, no LLM
.venv/bin/python -m scripts.claim_audit                                      # judge audit of sampled claims
.venv/bin/python -m scripts.eval_review                                      # check references against cited abstracts
.venv/bin/python -m scripts.judge_agreement results/<run>/judge_samples_labelled.csv
```

Evaluation options:

- `make eval-generate ARGS="--pipelines vector,graph --limit 5"` runs a subset.
- `make eval-score ARGS=--rescore-failed` re-runs only metrics that failed with errors.
- `.venv/bin/python -m backend.evaluation.run_eval --report-only --date <YYYY-MM-DD> --out results/<run>` rebuilds the report from cached scores.
- Each run writes `summary.md`, `summary.json`, `per_question.csv` and `judge_samples.csv` to `results/`.

Tests that call real services are marked `integration` and skipped by default.

## Next steps

Agent improvements:

- Match question words to concept names and synonyms (type 2 diabetes, endometrial cancer, preeclampsia)
- Fewer abstentions when the retrieved sources are good
- Better retrieval for definition questions

Evaluation v2:

- Include the reference answer in the score cache key
- Leave grade-only statements out of faithfulness
- Give the answer model and the judge whole abstracts, or at least the conclusion chunk
- Label more not-supported judge verdicts

Later:

- More women's health conditions

## License

[MIT](LICENSE)

## Acknowledgements

- [PubMed and NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/): search and paper metadata
- [PubTator3](https://www.ncbi.nlm.nih.gov/research/pubtator3/): entity and relation annotations
- [MedCPT](https://github.com/ncbi/MedCPT): query encoder, article encoder and cross-encoder

The repository contains no PubMed data. The ingestion steps download it into `data/`, which is not tracked.
