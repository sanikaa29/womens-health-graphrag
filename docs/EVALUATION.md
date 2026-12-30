# Evaluation

Results of the two evaluation runs: the first compares the three pipelines, the second compares agent v1 with agent v2. Metric definitions, the question set and the two-stage scoring process are described in [ARCHITECTURE.md](ARCHITECTURE.md#evaluation).

## Contents

1. [Method](#method)
2. [Three pipelines](#three-pipelines)
3. [Judge validation](#judge-validation)
4. [Agent v2](#agent-v2)
5. [Known limitations](#known-limitations)

## Method

- 40 questions with reviewed reference answers: 10 fact, 10 comparison, 10 contested, 5 multi-hop, 5 that the corpus cannot answer.
- Answers from `gemini-3.5-flash-lite`. Scored by a local `qwen3:8b` judge with Ragas 0.4.4, plus project checks for citations, grades and contradictions.
- Two stages: generation (all pipelines, cached answers), then scoring (local judge only).
- Intervals are 95% percentile bootstrap intervals over questions: 1,000 resamples, fixed seed.
- Counts in brackets are the answers each metric applies to. Ragas metrics skip abstentions; an abstention on an answerable question scores 0 for answer correctness.

## Three pipelines

All three pipelines, with agent v1. The agent was then improved and evaluated again; see [Agent v2](#agent-v2).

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

## Judge validation

- 20 faithfulness verdicts were labelled by hand: 15 the judge called supported and 5 it called not supported.
- The labels agreed with 14 of the 15 supported verdicts and 0 of the 5 not supported.
- Weighted by how often each verdict occurs in the run (760 supported, 32 not), agreement is about 90%.
- The not-supported verdicts were unreliable. The judge required a claim to be the only finding in the context, and did not link statements about a grade to the lines stating that grade.
- Weighted, about 94% of statements are supported by the hand labels against the judge's 96%, so faithfulness is likely overstated by about 0.02.
- Twenty labels leave wide bounds on all of these figures.

## Agent v2

What changed in the agent (and in the shared pipeline code, so vector and GraphRAG answers use the same checks):

- **Concept matching:** question words also match concept names by joined spelling ("pre-eclampsia" and "preeclampsia"), by PubTator mention text (at least 4 characters and 3 papers, unique to one concept, tagged in at least half of the papers whose title or abstract contains it) and by a hand-written list of 15 synonyms such as "high blood pressure" for Hypertension. The text spellings of preeclampsia were also merged into the MeSH concept in the graph.
- **Abstention guard:** when the model replies that the sources do not answer the question although the evidence is strong (three sources well above the relevance threshold, or a finding with two or more papers linking two concepts of the question), it is asked once more. A second abstention stands.
- **Citation check (warning only):** each cited sentence is compared with the text of the papers it cites. A warning is added when a number in the sentence is in none of them, or when the sentence shares few content words with them. The answer is not changed.

Each change was tuned and measured on a separate development set (25 questions built from graph findings and 30 routing questions), not on the 40 test questions. Hybrid retrieval (BM25 keyword search fused with MedCPT by reciprocal rank fusion) was also tested there and not adopted: recall@8 of the findings' papers fell from 0.677 to 0.639.

Agent v1 against agent v2 on the same 40 questions. Both runs used the same answer model, judge, judge settings and metric definitions. Paired differences use 1,000 bootstrap resamples with a fixed seed. Each difference counts only the questions both versions answered, so the 3 questions agent v1 abstained on are left out of the Ragas metrics; for answer correctness they count as 0 in v1.

| Metric | Agent v1 | Agent v2 | Difference (v2 − v1) |
|---|---|---|---|
| Faithfulness | 0.96 [0.94, 0.98] (32) | 0.97 [0.96, 0.99] (35) | +0.01 [−0.02, +0.03] |
| Context precision | 0.82 [0.76, 0.88] (32) | 0.82 [0.75, 0.87] (35) | −0.01 [−0.02, 0.00] |
| Context recall | 0.96 [0.92, 0.99] (32) | 0.92 [0.87, 0.98] (35) | −0.02 [−0.05, 0.00] |
| Response relevancy | 0.84 [0.77, 0.89] (32) | 0.86 [0.79, 0.90] (35) | +0.01 [−0.08, +0.10] |
| Relevancy, no noncommittal penalty | 0.87 [0.84, 0.89] (32) | 0.89 [0.87, 0.91] (35) | +0.01 [−0.01, +0.04] |
| Answer correctness | 0.58 [0.50, 0.65] (35) | 0.63 [0.59, 0.67] (35) | +0.06 [−0.00, +0.12] |
| Citation precision | 0.90 [0.86, 0.94] (32) | 0.94 [0.91, 0.97] (35) | +0.04 [+0.003, +0.07] |
| Contradiction recall | 9/10 | 8/10 | −0.10 [−0.33, 0.00] |

| | Agent v1 | Agent v2 |
|---|---|---|
| Abstained on answerable questions | 3 of 35 | 0 of 35 |
| Abstained on unanswerable questions | 5 of 5 | 5 of 5 |
| Grades stated that match the graph | 43 of 43 | 43 of 43 (1 more not resolvable to a finding) |
| Router, development set (30) | 24 | 27 |
| Router, held-out set (30) | 25 | 27 |
| Latency per answer, median / 95th percentile | 5.5 s / 8.9 s | 6.4 s / 11.2 s |

What the intervals support:

- **Citation precision rose** by 0.04, and its interval only just excludes 0 (lower bound +0.003). The answers were generated again for v2, so this difference also contains generation variance (see [Known limitations](#known-limitations)).
- **Abstentions on answerable questions fell from 3 to 0.** The guard asked the model again on q01, q07 and q20, which v1 abstained on, and on q28; all four retried answers were scored with faithfulness 1.0. The 5 unanswerable questions were still declined.
- **Answer correctness rose by 0.06, but the interval includes 0.** About 0.05 of the gain comes from the three former abstentions, which scored 0.46, 0.59 and 0.68 instead of 0.
- **No other difference is supported.** Faithfulness, relevancy, context precision and context recall changed by 0.02 or less, and their intervals include or touch 0. Contradiction recall fell from 9 to 8 of 10. The change is q26, where both versions received the same findings but v2 cited 2 papers instead of 6. That is generation variance, not an effect of the changes.

Routing:

- **Development set:** 24 → 27 of 30. This is the cleaner result, since the questions were written before any change was made. Both counts were measured on the rebuilt graph.
- **Held-out set:** 25 → 27 of 30. This set is not independent of the changes. The synonyms and the preeclampsia merge were chosen knowing its three concept-matching misses (type 2 diabetes, endometrial cancer, preeclampsia), which are now routed correctly. One definition question that v1 routed correctly (anti-Müllerian hormone) now goes to the graph, because the new matching finds a strong AMH finding.

Citation check:

- Checked offline on 70 earlier agent answers, it raised no warnings.
- When one number in a cited sentence was changed, it flagged 14 of 18 sentences.
- When a sentence's citation was swapped for another paper from the same answer, it flagged only 89 of 307. Papers cited in one answer share most of their vocabulary.
- In the v2 run it raised one warning on 40 answers, and that was a false alarm: a source's 10.61% rounded to 10.6%.
- It checks wording and numbers. It is not hallucination detection.

Judge validation was not repeated for v2. The figures from the first run (see [Judge validation](#judge-validation)) were reused, since the judge, its settings and the faithfulness metric are unchanged.

## Known limitations

- **Generation variance:** answers from identical inputs can differ. On 17 pairs where the agent and GraphRAG had the same findings, sources and prompt, answer correctness differed by 0.10 on average. The intervals cover the choice of questions, not this variation, and the v1 against v2 comparison includes it.
- **Vector and GraphRAG not re-evaluated:** their figures come from the first run. The abstention guard and the citation check now apply to them too.
- **Definition and method questions:** questions that ask what a concept is, how it is measured or what doses trials use go to the graph when a strong or Conflicting finding links that concept to PCOS (three held-out and two development questions). The answer then reports findings rather than a definition or method.
- **Concept matching:** the synonym list has 15 hand-written entries. Mention aliases need at least 3 papers and a 50% tagging rate, so rare spellings are still missed.
- **Abstention guard:** "strong evidence" is decided from re-ranking scores and finding links. A retry costs one more LLM call, and a question whose strong sources are off-topic can still be retried.
- **Citation check:** it catches changed numbers far better than citations to the wrong paper, and flags rounded numbers.
- **Answer correctness:** true statements missing from the reference count as errors. This costs the graph-based answers most, because they report more findings.
- **Judge:** its not-supported verdicts are unreliable (see [Judge validation](#judge-validation)), and it was validated on 20 labelled verdicts from the first run only.
- **Small sets:** 40 test questions, 25 development answer questions and 30 development routing questions; intervals are wide, and a single question moves contradiction recall by 0.10.
- **One chunk per paper:** retrieval keeps the best chunk of each paper, and 388 abstracts span more than one chunk, so a conclusion can be missing from the context.
