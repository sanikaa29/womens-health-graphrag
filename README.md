# Women's Health GraphRAG

An evidence-weighted retrieval-augmented generation (RAG) system that answers questions about women's health from PubMed literature, starting with polycystic ovary syndrome (PCOS). It compares vector, graph and agentic retrieval on one shared corpus. All three pipelines work end to end today; evaluation is next.

> **Disclaimer:** this is a research tool, not medical advice.

## What works now

- **PubMed ingestion for PCOS:** 3,000 papers (2015 to 2026, English, with abstracts), chosen in priority order: meta-analyses and systematic reviews first, then randomized controlled trials, then other research balanced by publication year. Each paper carries a study type and an evidence weight from `config/evidence_weights.yaml`, plus biomedical entity and relation annotations from PubTator3.
- **Chunk store:** abstracts are split into 3,498 chunks of at most 512 tokens along section and sentence boundaries, stored in SQLite with the papers, sentences, entities and relations.
- **MedCPT embeddings in Pinecone:** every chunk is embedded with the MedCPT article encoder (768 dimensions, dot product) and indexed in a serverless Pinecone index, one namespace per condition.
- **Cross-encoder re-ranking:** a question is embedded with the MedCPT query encoder, the top 50 chunks are re-scored by the MedCPT cross-encoder, and the best chunk per paper is kept.
- **Vector RAG via `POST /query/rag`:** an LLM (Gemini, or a local model through Ollama) writes a short plain-language answer that cites PubMed IDs. Every citation is checked against the retrieved sources: citations to other PMIDs are removed, and uncited factual sentences are flagged.
- **Claim extraction with quote verification:** an LLM reads the results and conclusions of each abstract and returns structured claims (treatment effects and associations, with subject, outcome, comparator, direction, significance and effect size). A claim is kept only if its quote appears word for word in the sentence it cites; the rest are logged with the reason they were rejected.
- **Concept normalization:** claim subjects and outcomes are linked to PubTator3 entities where the text supports it, otherwise kept as text concepts. Spellings, plurals and abbreviations of the same concept are merged (abbreviations only when their MedCPT embeddings agree), arm labels such as "combination group" stay scoped to their paper, and reviewed merges and exceptions live in `config/concept_overrides.yaml`.
- **Graded findings in Neo4j:** claims about the same subject, outcome and active comparator form a finding. Each paper takes one stance on it (positive, no effect, negative or mixed), weighted by study design and stated significance. A finding is graded **High**, **Moderate** or **Low** by the weight behind its leading direction, or **Conflicting** when less than 75% of the weight agrees (`config/evidence_grading.yaml`). Claims that agree or disagree across papers are linked with `SUPPORTS` and `CONTRADICTS`.
- **GraphRAG via `POST /query/graphrag`:** the question is matched to concepts in the graph, the most relevant findings are selected, and the LLM answers from those findings first (grade, agreement and each paper's stance, study type, year and exact quote), with the re-ranked chunks as background. It must report each grade as given and name both sides when papers disagree. The response includes the findings and a small subgraph of findings, concepts and papers.
- **Agent RAG via `POST /query/agent`:** a LangGraph state graph decides, per question, whether to answer from the evidence graph, from vector search, or not at all. Routing is rule-based (patterns and thresholds in `config/agent.yaml`) and adds no LLM call: the only call is the final answer.
  - **Safety check:** questions about the asker's own symptoms, diagnosis, treatment or doses get a fixed response pointing to a health professional, without retrieval or an LLM call.
  - **Comparison planning:** "A versus B for C" is split into one retrieval query per option, sharing the context, and the results are merged.
  - **Routing:** the graph route is taken when a finding links two concepts of the question and is backed by at least two papers, is Conflicting, or answers a comparison head to head; otherwise the vector route. If Neo4j is down, the agent answers on the vector route.
  - **Explainable trace:** every step records its decision, the reason and its time, including the retrieval timing breakdown and any Pinecone retries. A router check over 20 labelled questions runs without the LLM.
- **Abstention:** when fewer than two retrieved papers pass the relevance threshold, the vector pipeline answers that the indexed research does not contain enough evidence, without calling the LLM. The graph pipeline and the agent do the same when, in addition, no finding matches the question.

## Architecture

```
Ingestion (run once per condition)

  s01 search PubMed     PubMed E-utilities: select 3,000 PMIDs by study-design tier
  s02 fetch metadata    titles, abstracts, MeSH terms, publication types, study type
  s03 fetch entities    PubTator3: entity and relation annotations
  s04 build store       sentence splitting, chunking by section and sentence, SQLite
  s05 embed and index   MedCPT article encoder -> Pinecone namespace
  s06 extract claims    LLM on results and conclusions -> claims, kept only if the quote
                        is found in the cited sentence
  s07 build graph       concept linking and merging, findings, stances, SUPPORTS and
                        CONTRADICTS links, grades -> Neo4j

Vector RAG (POST /query/rag)

  question
    -> MedCPT query encoder
    -> Pinecone: top 50 chunks (optional year and study-type filters)
    -> chunk store: chunk text and paper details
    -> MedCPT cross-encoder: re-rank, keep the best chunk per paper, top 8
    -> fewer than 2 above RETRIEVAL_MIN_SCORE?  yes: abstain, no LLM call
    -> LLM with the versioned prompt backend/prompts/answer_v1.md
    -> citation check against the sources
    -> answer, citations, sources, warnings, timings, token usage

GraphRAG (POST /query/graphrag)

  question
    -> the same retrieval: top 8 re-ranked chunks; their papers are the seeds
    -> concept matching: question words against concept names and aliases
    -> Neo4j (read-only, with a time limit): findings on a matched concept or with a seed paper
    -> top 5 findings: two matched concepts first, then concept matches, seed papers
       and number of papers
    -> retrieval insufficient and no finding matched?  yes: abstain, no LLM call
    -> LLM with backend/prompts/answer_graph_v1.md: findings first, then 5 chunks as background
    -> citation check against the findings' papers and the chunks
    -> answer, citations, findings with grades and stances, subgraph, timings, token usage

Agent RAG (POST /query/agent), a LangGraph state graph; only synthesize calls the LLM

  safety        personal medical request?  yes: fixed response, stop
  classify      comparison, risk, fact or open, by pattern
  plan          comparison: one query per option with the shared context; else the question
  retrieve      the vector retrieval for each query, merged to the best chunk per paper
  graph_lookup  concept matching and finding selection as in GraphRAG (skipped if Neo4j is down)
  route         graph: a finding links two question concepts and has 2+ papers, is
                Conflicting, or answers the comparison head to head
                vector: otherwise;  abstain: retrieval insufficient and no finding
  synthesize    the graph or vector prompt, citation check
    -> the pipeline's response plus route and agent_trace
```

All ingestion steps cache raw API responses under `data/cache/`, skip work that is already done and can be rerun safely. At query time the models are read from the local Hugging Face cache only; nothing is downloaded while serving. If Neo4j is unavailable, `/query/graphrag` returns 503, `/query/rag` keeps working, `/query/agent` answers on the vector route, and `GET /health` reports the service as degraded.

Four commands use the pipelines without the API:

```bash
.venv/bin/python -m scripts.search "Is PCOS associated with depression?"    # ranked sources only
.venv/bin/python -m scripts.ask "Is PCOS associated with depression?"       # vector answer
.venv/bin/python -m scripts.compare "Is PCOS associated with depression?"   # all three pipelines side by side
.venv/bin/python -m scripts.router_check                                     # agent routes for 20 labelled questions, no LLM
```

`scripts.compare` takes `--pipelines vector,graph,agent` to run a subset.

Tests and lint: `make test` and `make lint`. Tests that call real services are marked `integration` and skipped by default.

## Claim extraction progress

Extraction runs in tier order (meta-analyses and systematic reviews first, newest first within each tier) and resumes where it stopped, so it can be spread over several days of API quota. As of 23 December 2026, 1,196 of the 3,000 papers have been processed, giving about 6,400 verified claims; the graph was last built from 1,046 papers and holds 4,003 findings. Papers that fail are retried on the next run.

## Examples

### Vector RAG

```bash
curl -X POST http://localhost:8000/query/rag \
  -H "Content-Type: application/json" \
  -d '{"question": "Does metformin improve insulin resistance in PCOS?"}'
```

Response (real output, trimmed: the answer is cut and only one citation and one source are shown):

```json
{
  "trace_id": "575857040eaa4f4e9bbd04160aef791d",
  "pipeline": "vector",
  "question": "Does metformin improve insulin resistance in PCOS?",
  "condition": "pcos",
  "answer": "Metformin is used to improve insulin sensitivity in polycystic ovary syndrome (PCOS) [PMID:40301112]. A meta-analysis concluded that metformin has significant effects on fasting blood glucose, fasting insulin, and the homeostatic model assessment of insulin resistance [PMID:34713480]. ...",
  "citations": [
    {
      "pmid": "34713480",
      "title": "Impact of pharmacological interventions on insulin resistance in women with polycystic ovary syndrome: A systematic review and meta-analysis of randomized controlled trials.",
      "year": 2022,
      "study_type": "Meta-Analysis",
      "journal": "Clinical endocrinology",
      "url": "https://pubmed.ncbi.nlm.nih.gov/34713480/"
    }
  ],
  "sources": [
    {
      "pmid": "34907435",
      "year": 2022,
      "study_type": "Randomized Controlled Trial",
      "evidence_weight": 0.8,
      "vector_score": 66.01,
      "rerank_score": 15.88,
      "rank": 1,
      "low_relevance": false
    }
  ],
  "insufficient_evidence": false,
  "warnings": [],
  "disclaimer": "Research summary, not medical advice.",
  "timings": {"retrieval_ms": 2883.8, "generation_ms": 2832.1, "total_ms": 5715.9},
  "usage": {"input_tokens": 4462, "output_tokens": 260, "cost_usd": 0.0},
  "finish_reason": "STOP",
  "prompt_version": "answer_v1",
  "models": {
    "query_encoder": "ncbi/MedCPT-Query-Encoder@d83a36c",
    "reranker": "ncbi/MedCPT-Cross-Encoder@71caf65",
    "llm": "gemini-3.5-flash-lite"
  }
}
```

### GraphRAG

```bash
curl -X POST http://localhost:8000/query/graphrag \
  -H "Content-Type: application/json" \
  -d '{"question": "Is metformin as effective as oral contraceptives for hirsutism?"}'
```

Response (real output, trimmed: one citation, one of five findings, part of the subgraph and no sources are shown):

```json
{
  "trace_id": "8893ff9096ee4ad6b701a8be252dc60c",
  "pipeline": "graph",
  "question": "Is metformin as effective as oral contraceptives for hirsutism?",
  "condition": "pcos",
  "answer": "The evidence graph grades this finding High that there is no difference in the impact on hirsutism when comparing metformin versus oral contraceptives [PMID:37554096] [PMID:27244814]. Similarly, the evidence graph grades this finding Moderate that there is no difference in hirsutism outcomes when comparing oral contraceptives with a combination treatment of metformin and oral contraceptives [PMID:37554096]. The evidence graph grades this finding Moderate that oral contraceptives improve hirsutism [PMID:37666459]. Meanwhile, the evidence graph grades this finding Moderate that metformin is ineffective for hirsutism [PMID:26892495].",
  "citations": [
    {
      "pmid": "37554096",
      "title": "Metformin and Combined Oral Contraceptive Pills in the Management of Polycystic Ovary Syndrome: A Systematic Review and Meta-analysis.",
      "year": 2024,
      "study_type": "Meta-Analysis",
      "journal": "The Journal of clinical endocrinology and metabolism",
      "url": "https://pubmed.ncbi.nlm.nih.gov/37554096/"
    }
  ],
  "findings": [
    {
      "finding_id": "pcos:tx:ent:Chemical:MESH:D008687>ent:Disease:MESH:D006628|vs:txt:oral contraceptives",
      "subject": "Metformin",
      "outcome": "Hirsutism",
      "comparator": "Oral contraceptives",
      "claim_type": "treatment_effect",
      "grade": "High",
      "agreement": 1.0,
      "direction": 0,
      "supporting": [
        {
          "pmid": "37554096",
          "study_type": "Meta-Analysis",
          "year": 2024,
          "stance": 0,
          "quote": "For hirsutism, no differences were seen when comparing metformin vs COCP, nor when comparing COCP vs combination treatment with metformin and COCP."
        },
        {
          "pmid": "27244814",
          "study_type": "Meta-Analysis",
          "year": 2016,
          "stance": 0,
          "quote": "Metformin and OCPs were similar in terms of impact on hirsutism."
        }
      ],
      "contradicting": [],
      "mixed": []
    }
  ],
  "graph": {
    "nodes": [
      {"id": "pcos:tx:ent:Chemical:MESH:D008687>ent:Disease:MESH:D006628|vs:txt:oral contraceptives", "kind": "finding", "label": "Metformin -> Hirsutism vs Oral contraceptives"},
      {"id": "ent:Chemical:MESH:D008687", "kind": "concept", "label": "Metformin"},
      {"id": "pmid:37554096", "kind": "paper", "label": "PMID 37554096 (Meta-Analysis, 2024)"}
    ],
    "edges": [
      {"source": "pcos:tx:ent:Chemical:MESH:D008687>ent:Disease:MESH:D006628|vs:txt:oral contraceptives", "target": "ent:Chemical:MESH:D008687", "kind": "subject", "stance": null},
      {"source": "pmid:37554096", "target": "pcos:tx:ent:Chemical:MESH:D008687>ent:Disease:MESH:D006628|vs:txt:oral contraceptives", "kind": "stance", "stance": 0}
    ]
  },
  "insufficient_evidence": false,
  "warnings": [],
  "disclaimer": "Research summary, not medical advice.",
  "timings": {"retrieval_ms": 3149.0, "graph_ms": 30.3, "generation_ms": 1599.9, "total_ms": 4779.2},
  "usage": {"input_tokens": 3670, "output_tokens": 154, "cost_usd": 0.0},
  "finish_reason": "STOP",
  "prompt_version": "answer_graph_v1"
}
```

### Agent RAG

```bash
curl -X POST http://localhost:8000/query/agent \
  -H "Content-Type: application/json" \
  -d '{"question": "Is metformin as effective as oral contraceptives for hirsutism?"}'
```

Response (real output, trimmed: citations, findings, subgraph and sources are left out; they have the same form as in the GraphRAG response):

```json
{
  "trace_id": "b643f8fb82354bb4828cdb97d8a714e0",
  "pipeline": "agent",
  "question": "Is metformin as effective as oral contraceptives for hirsutism?",
  "condition": "pcos",
  "answer": "The evidence graph grades this finding High [PMID:37554096] [PMID:27244814]. When comparing metformin and oral contraceptives, no differences were found in their impact on hirsutism [PMID:37554096] [PMID:27244814]. Similarly, the evidence graph grades this finding Moderate [PMID:37554096], and no differences in hirsutism were observed when comparing oral contraceptives to combination treatment with metformin and oral contraceptives [PMID:37554096].",
  "route": "graph",
  "agent_trace": [
    {"node": "safety", "decision": "pass", "reason": "no personal medical request", "ms": 0.0},
    {"node": "classify", "decision": "comparison", "reason": "matched \"as effective as\"", "ms": 0.0},
    {"node": "plan", "decision": "2 queries", "reason": "one query per option: metformin hirsutism pcos; oral contraceptives hirsutism pcos", "ms": 0.4},
    {"node": "retrieve", "decision": "sufficient", "reason": "8 papers from 2 queries, 8 above threshold; encode 46 ms, vector search 1,310 ms, chunk lookup 21 ms, re-rank 4,027 ms", "ms": 5404.2},
    {"node": "graph_lookup", "decision": "5 findings", "reason": "concepts: Metformin, Hirsutism, Oral contraceptives", "ms": 60.5},
    {"node": "route", "decision": "graph", "reason": "comparison answered by finding Metformin -> Hirsutism vs Oral contraceptives: 2 papers, High", "ms": 0.0},
    {"node": "synthesize", "decision": "answered", "reason": "graph answer with 2 citations", "ms": 2046.2}
  ],
  "insufficient_evidence": false,
  "warnings": [],
  "timings": {"retrieval_ms": 5404.2, "graph_ms": 60.4, "generation_ms": 2046.2, "total_ms": 7523.1},
  "usage": {"input_tokens": 4151, "output_tokens": 131, "cost_usd": 0.0},
  "finish_reason": "STOP",
  "prompt_version": "answer_graph_v1"
}
```

On the same question, vector RAG abstains: the retrieved chunks alone do not state the comparison, while the graph holds it as a finding from two meta-analyses.

All three endpoints accept the same body: `question`, plus `condition` (default `pcos`), `top_n` (1 to 20, default 8) and `filters` (`year_from`, `year_to`, `study_types`). Stances are `1`, `0`, `-1` or `"mixed"`; a supporting paper shares the finding's direction, a contradicting one points the other way or finds no effect against an effect. Every response carries an `X-Trace-Id` header. `GET /health` reports whether the chunk store, Pinecone, the models and Neo4j are available.

## Setup

### Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Docker, for Neo4j (the graph store)
- A [Pinecone](https://www.pinecone.io/) API key
- A Gemini API key, or [Ollama](https://ollama.com/) for local answers and extraction
- An NCBI API key and contact email for E-utilities (requests are kept under 10 per second)

### Steps

```bash
cp .env.example .env    # then fill in the keys
make setup              # virtual environment and dependencies
make neo4j-up           # start Neo4j in Docker
make check              # check every service the project uses
make ingest             # steps s01 to s04
make index              # step s05: embed and index in Pinecone
.venv/bin/python -m ingestion.s06_extract_claims --condition pcos --order tier   # step s06
make graph              # step s07: build the claim graph in Neo4j
make api                # serve the API on http://localhost:8000
```

Notes:

- All configuration lives in `.env`; `.env.example` lists every setting with its default.
- `make check` reports each service as PASS, FAIL or SKIP and fails only when a required service fails. Neo4j, Pinecone, NCBI and PubTator3 are always required, as is the answer provider set by `ANSWER_LLM_PROVIDER`: Gemini when it is `gemini`, Ollama when it is `ollama`. When Gemini is not the provider its check is informational; when Ollama is not the provider it is skipped.
- The first `make index` downloads the MedCPT article and query encoders from Hugging Face, and the first search needs the cross-encoder, which can be fetched with `hf download ncbi/MedCPT-Cross-Encoder`.
- Claim extraction stops by itself when the provider's quota runs out and continues from the next unfinished paper when run again. `--pmids` extracts chosen papers first, and `--limit` with `--sample-seed` takes a fixed sample for review.
- `make graph` skips the rebuild when neither the claims nor the rules have changed; pass `ARGS=--force` to rebuild anyway.
- Answer costs are reported from token counts; set `LLM_INPUT_PRICE_PER_M` and `LLM_OUTPUT_PRICE_PER_M` to your provider's prices per million tokens (both default to 0).

## Roadmap

- Finish claim extraction for all 3,000 PCOS papers and rebuild the graph
- Evaluation of the three pipelines with Ragas, including route accuracy on a larger question set
- Better retrieval for definition questions (for example the Rotterdam criteria), which all three pipelines currently abstain on
- A web interface, including the findings subgraph
- More women's health conditions

## Data sources

- [PubMed E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/): search and paper metadata
- [PubTator3](https://www.ncbi.nlm.nih.gov/research/pubtator3/): biomedical entity and relation annotations
- [MedCPT](https://github.com/ncbi/MedCPT): the [query encoder](https://huggingface.co/ncbi/MedCPT-Query-Encoder), [article encoder](https://huggingface.co/ncbi/MedCPT-Article-Encoder) and [cross-encoder](https://huggingface.co/ncbi/MedCPT-Cross-Encoder)

The repository contains no PubMed data: the ingestion steps download it into `data/`, which is not tracked.

## License

[MIT](LICENSE)
