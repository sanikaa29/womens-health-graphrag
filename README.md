# Women's Health GraphRAG

A research assistant that answers questions about polycystic ovary syndrome (PCOS) from 3,000 PubMed papers, weighting the evidence by study design and comparing vector, graph and agent retrieval on the same corpus. It is a research tool, not medical advice.

## Key results

Measured on 40 reviewed test questions; intervals are 95% bootstrap intervals over questions. Details in [docs/EVALUATION.md](docs/EVALUATION.md).

- **Conflicting evidence:** the agent cited both sides of a disagreement on 9 of 10 contested questions, against 5 of 10 for vector RAG. The paired interval (+0.40 [0.00, +0.78]) makes this suggestive, not significant.
- **Grades and refusals:** every evidence grade stated in an answer matched the graph's grade (GraphRAG 55/55, agent 43/43). All three pipelines declined all 5 questions the corpus cannot answer.
- **Faithfulness:** 0.94 to 0.97 across the pipelines, scored by a local qwen3:8b judge. Hand labels of 20 judge verdicts agreed about 90% of the time when weighted by verdict frequency; the judge's not-supported verdicts were unreliable, and faithfulness is likely overstated by about 0.02.
- **Agent v2:** false refusals on answerable questions fell from 3 to 0 of 35, and citation precision rose from 0.90 to 0.94 (paired difference +0.04 [+0.003, +0.07]). Router accuracy on a separate development set rose from 24 to 27 of 30.

## How it works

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
```

- **Vector RAG:** MedCPT query embeddings search abstract chunks in Pinecone, a MedCPT cross-encoder re-ranks them, and the answer cites PubMed IDs that are checked against the retrieved sources.
- **Evidence graph:** an LLM extracts claims from each abstract, and a claim is kept only if its quote appears word for word in the source sentence. Claims are grouped into findings in Neo4j, with each paper's stance and links between contradicting claims.
- **Grading:** each paper counts once per finding, weighted by study design (meta-analysis and systematic review 1.0 down to case report 0.1). A finding is High, Moderate, Low, or Conflicting when less than 75% of the weight agrees.
- **GraphRAG:** question words are matched to graph concepts, and the top findings with their grades, stances and quotes are given to the answer model, which must state each grade and name both sides of a conflict.
- **Agent RAG:** a LangGraph pipeline routes each question by rules, with no extra LLM call, to the graph, to vector search, to an abstention when the evidence is insufficient, or to a fixed safety response for personal medical questions. Every step is recorded in a trace.

Design, schema and API details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Evaluation

Agent v1 against agent v2 on the same 40 questions, with paired differences (v2 − v1). Counts in brackets are the answers each metric applies to.

| Metric | Agent v1 | Agent v2 | Difference |
|---|---|---|---|
| Faithfulness | 0.96 [0.94, 0.98] (32) | 0.97 [0.96, 0.99] (35) | +0.01 [−0.02, +0.03] |
| Context precision | 0.82 [0.76, 0.88] (32) | 0.82 [0.75, 0.87] (35) | −0.01 [−0.02, 0.00] |
| Context recall | 0.96 [0.92, 0.99] (32) | 0.92 [0.87, 0.98] (35) | −0.02 [−0.05, 0.00] |
| Relevancy, no noncommittal penalty | 0.87 [0.84, 0.89] (32) | 0.89 [0.87, 0.91] (35) | +0.01 [−0.01, +0.04] |
| Answer correctness | 0.58 [0.50, 0.65] (35) | 0.63 [0.59, 0.67] (35) | +0.06 [−0.003, +0.12] |
| Citation precision | 0.90 [0.86, 0.94] (32) | 0.94 [0.91, 0.97] (35) | +0.04 [+0.003, +0.07] |
| Contradiction recall | 9/10 | 8/10 | −0.10 [−0.33, 0.00] |
| Abstained on answerable questions | 3 of 35 | 0 of 35 | |
| Router, development set | 24 of 30 | 27 of 30 | |

Only the citation precision interval excludes zero, and only just; the other differences are not supported. Agent v2 added name variants and synonyms to concept matching, one retry when the model abstains despite strong evidence, and a warning-only citation check.

Method:

- 40 questions with reviewed reference answers: 10 fact, 10 comparison, 10 contested, 5 multi-hop and 5 the corpus cannot answer. Agent changes were tuned on a separate development set.
- Answers from `gemini-3.5-flash-lite`, scored by a local `qwen3:8b` judge with Ragas 0.4.4, plus project checks for citations, grades and contradictions.
- 95% percentile bootstrap intervals over questions, 1,000 resamples with a fixed seed; differences are paired on the same questions.

The three-way comparison of vector, GraphRAG and agent, the judge validation, the full v1 against v2 analysis and the complete list of limitations are in [docs/EVALUATION.md](docs/EVALUATION.md).

## Tech stack

Python 3.12, FastAPI, PubMed E-utilities, PubTator3, SQLite, MedCPT, Pinecone, Neo4j 5, LangGraph, Gemini or Ollama, Ragas, LangSmith (optional), React with Vite and TypeScript.

## Quickstart

The web interface runs without any services or keys, from a committed sample of answers and evaluation results (Node 24):

```bash
VITE_DATA_MODE=sample make frontend    # http://localhost:5173
```

The API needs Python 3.12 with uv, Docker, and Pinecone, Gemini (or Ollama) and NCBI keys in `.env`:

```bash
cp .env.example .env    # then add the keys
make setup
make neo4j-up
make api                # http://localhost:8000
curl -X POST http://localhost:8000/query/agent \
  -H "Content-Type: application/json" \
  -d '{"question": "Is metformin as effective as oral contraceptives for hirsutism?"}'
```

Answering needs the corpus to be built first (`make ingest`, `make index`, claim extraction and `make graph`); see [Running the full system](docs/ARCHITECTURE.md#running-the-full-system) and the [command reference](docs/ARCHITECTURE.md#command-reference).

## Limitations

- **Small evaluation:** 40 test questions give wide intervals; one question moves contradiction recall by 0.10, and answers from identical inputs vary between runs.
- **Local judge:** the Ragas metrics come from an 8B local model validated on 20 hand-labelled verdicts, and its not-supported verdicts are unreliable.
- **Routing:** questions asking what a concept is or how it is measured can be routed to the graph, which then reports findings instead of a definition.
- **Scope:** one condition (PCOS), abstracts only, and the best chunk of each paper, so a conclusion can be missing from the context.

## License

[MIT](LICENSE)

## Acknowledgements

- [PubMed and NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/): search and paper metadata
- [PubTator3](https://www.ncbi.nlm.nih.gov/research/pubtator3/): entity and relation annotations
- [MedCPT](https://github.com/ncbi/MedCPT): query encoder, article encoder and cross-encoder

The repository contains no PubMed data. The ingestion steps download it into `data/`, which is not tracked.
