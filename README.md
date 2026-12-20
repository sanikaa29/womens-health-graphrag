# Women's Health GraphRAG

An evidence-weighted retrieval-augmented generation (RAG) system that answers questions about women's health from PubMed literature, starting with polycystic ovary syndrome (PCOS). It is built to compare vector, graph and agentic retrieval on one shared corpus; the vector pipeline works end to end today.

> **Disclaimer:** this is a research tool, not medical advice.

## What works now

- **PubMed ingestion for PCOS:** 3,000 papers (2015 to 2026, English, with abstracts), chosen in priority order: meta-analyses and systematic reviews first, then randomized controlled trials, then other research balanced by publication year. Each paper carries a study type and an evidence weight from `config/evidence_weights.yaml`, plus biomedical entity and relation annotations from PubTator3.
- **Chunk store:** abstracts are split into 3,498 chunks of at most 512 tokens along section and sentence boundaries, stored in SQLite with the papers, sentences, entities and relations.
- **MedCPT embeddings in Pinecone:** every chunk is embedded with the MedCPT article encoder (768 dimensions, dot product) and indexed in a serverless Pinecone index, one namespace per condition.
- **Cross-encoder re-ranking:** a question is embedded with the MedCPT query encoder, the top 50 chunks are re-scored by the MedCPT cross-encoder, and the best chunk per paper is kept.
- **Cited answers via `POST /query/rag`:** an LLM (Gemini, or a local model through Ollama) writes a short plain-language answer that cites PubMed IDs. Every citation is checked against the retrieved sources: citations to other PMIDs are removed, and uncited factual sentences are flagged.
- **Abstention:** when fewer than two retrieved papers pass the relevance threshold, the API answers that the indexed research does not contain enough evidence, without calling the LLM.

## Architecture

```
Ingestion (run once per condition)

  s01 search PubMed     PubMed E-utilities: select 3,000 PMIDs by study-design tier
  s02 fetch metadata    titles, abstracts, MeSH terms, publication types, study type
  s03 fetch entities    PubTator3: entity and relation annotations
  s04 build store       sentence splitting, chunking by section and sentence, SQLite
  s05 embed and index   MedCPT article encoder -> Pinecone namespace

Question answering (POST /query/rag)

  question
    -> MedCPT query encoder
    -> Pinecone: top 50 chunks (optional year and study-type filters)
    -> chunk store: chunk text and paper details
    -> MedCPT cross-encoder: re-rank, keep the best chunk per paper, top 8
    -> fewer than 2 above RETRIEVAL_MIN_SCORE?  yes: abstain, no LLM call
    -> LLM with the versioned prompt backend/prompts/answer_v1.md
    -> citation check against the sources
    -> answer, citations, sources, warnings, timings, token usage
```

All ingestion steps cache raw API responses under `data/cache/`, skip work that is already done and can be rerun safely. At query time the models are read from the local Hugging Face cache only; nothing is downloaded while serving. The evidence weight of each paper is stored with its chunks but does not affect ranking yet.

## Setup

### Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Docker, for Neo4j (used by the graph pipeline on the roadmap; `make check` expects it)
- A [Pinecone](https://www.pinecone.io/) API key
- A Gemini API key, or [Ollama](https://ollama.com/) for local answers
- An NCBI API key and contact email for E-utilities (requests are kept under 10 per second)

### Steps

```bash
cp .env.example .env    # then fill in the keys
make setup              # virtual environment and dependencies
make neo4j-up           # start Neo4j in Docker
make check              # check every service the project uses
make ingest             # steps s01 to s04
make index              # step s05: embed and index in Pinecone
make api                # serve the API on http://localhost:8000
```

Notes:

- All configuration lives in `.env`; `.env.example` lists every setting with its default.
- `make check` reports each service as PASS, FAIL or SKIP and fails only when a required service fails. Neo4j, Pinecone, NCBI and PubTator3 are always required, as is the answer provider set by `ANSWER_LLM_PROVIDER`: Gemini when it is `gemini`, Ollama when it is `ollama`. When Gemini is not the provider its check is informational; when Ollama is not the provider it is skipped.
- The first `make index` downloads the MedCPT article and query encoders from Hugging Face, and the first search needs the cross-encoder, which can be fetched with `hf download ncbi/MedCPT-Cross-Encoder`.
- Answer costs are reported from token counts; set `LLM_INPUT_PRICE_PER_M` and `LLM_OUTPUT_PRICE_PER_M` to your provider's prices per million tokens (both default to 0).

Two commands use the same pipeline without the API:

```bash
.venv/bin/python -m scripts.search "Is PCOS associated with depression?"   # ranked sources only
.venv/bin/python -m scripts.ask "Is PCOS associated with depression?"      # full cited answer
```

Tests and lint: `make test` and `make lint`. Tests that call real services are marked `integration` and skipped by default.

## Example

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

The request body also accepts `condition` (default `pcos`), `top_n` (1 to 20, default 8) and `filters` (`year_from`, `year_to`, `study_types`). Every response carries an `X-Trace-Id` header. `GET /health` reports whether the chunk store, Pinecone and the models are available.

## Roadmap

- GraphRAG over Neo4j with claim-level evidence and contradiction detection
- Agentic routing between the vector and graph pipelines with LangGraph
- Evaluation of all pipelines with Ragas
- A web interface
- More women's health conditions

## Data sources

- [PubMed E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/): search and paper metadata
- [PubTator3](https://www.ncbi.nlm.nih.gov/research/pubtator3/): biomedical entity and relation annotations
- [MedCPT](https://github.com/ncbi/MedCPT): the [query encoder](https://huggingface.co/ncbi/MedCPT-Query-Encoder), [article encoder](https://huggingface.co/ncbi/MedCPT-Article-Encoder) and [cross-encoder](https://huggingface.co/ncbi/MedCPT-Cross-Encoder)

The repository contains no PubMed data: the ingestion steps download it into `data/`, which is not tracked.

## License

[MIT](LICENSE)
