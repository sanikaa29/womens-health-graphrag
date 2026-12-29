from backend.evaluation.metrics import (
    GRADE_STATEMENT,
    abstained,
    cited_clauses,
    cited_sentences,
    cites_both_sides,
    contexts,
    grade_checks,
    grade_only,
    mean,
    paper_text,
    percentile,
    share,
    without_grade,
)
from backend.pipelines.vector_rag import LLM_ABSTENTION
from tests.eval_fakes import finding, question, response


def test_cited_sentences_keep_their_tags_and_trailing_tags_join_the_sentence_before() -> None:
    answer = (
        "Letrozole helps [PMID:1] [PMID:2]. The sources disagree. "
        "Metformin is safe. [PMID:3] Dose matters [PMID:3][PMID:4]."
    )

    sentences = cited_sentences(answer)

    assert [(s.text, s.pmids) for s in sentences] == [
        ("Letrozole helps.", ["1", "2"]),
        ("Metformin is safe.", ["3"]),
        ("Dose matters.", ["3", "4"]),
    ]


def test_vector_contexts_are_the_passing_chunks() -> None:
    assert contexts(response()) == [
        "PMID 111 (Meta-Analysis, 2020): Findings of 111.",
        "PMID 222 (Meta-Analysis, 2020): Findings of 222.",
    ]


def test_graph_contexts_put_findings_before_background_chunks() -> None:
    graph = response(pipeline="graph", findings=[finding()])

    result = contexts(graph)

    assert result[0].startswith("Finding: Metformin -> Hirsutism vs Oral contraceptives")
    assert '- PMID 111 (Meta-Analysis, 2020), stance 0: "Quote 111."' in result[0]
    assert result[1:] == contexts(response())


def test_agent_contexts_follow_the_route() -> None:
    assert contexts(response(pipeline="agent", route="vector")) == contexts(response())
    assert contexts(response(pipeline="agent", route="graph", findings=[finding()]))[0].startswith(
        "Finding:"
    )
    assert contexts(response(pipeline="agent", route="abstain")) == []


def test_paper_text_joins_the_chunk_and_the_finding_quote() -> None:
    graph = response(pipeline="graph", findings=[finding()])

    assert paper_text(graph, "111") == (
        "PMID 111 (Meta-Analysis, 2020)\nFindings of 111.\nMetformin -> Hirsutism: Quote 111."
    )
    assert paper_text(graph, "333") == ""  # below the relevance threshold
    assert paper_text(graph, "999") == ""


def test_abstentions_are_recognised_in_every_form() -> None:
    assert abstained(response(insufficient=True))
    assert abstained(response(LLM_ABSTENTION, cited=()))
    assert abstained(response(pipeline="agent", route="safety"))
    assert not abstained(response())


def test_contradiction_recall_needs_a_citation_from_each_side() -> None:
    contested = question(type_="contested")

    assert cites_both_sides(contested, response(cited=("111", "222")))
    assert not cites_both_sides(contested, response(cited=("111",)))
    assert not cites_both_sides(contested, response(cited=()))


def test_summary_statistics() -> None:
    assert share([True, False, True, True]) == 0.75
    assert share([]) is None
    assert mean([1.0, None, 0.0, float("nan")]) == 0.5
    assert mean([None]) is None
    assert percentile([100.0, 200.0, 300.0, 400.0], 50) == 250.0
    assert percentile([], 95) is None


GRADED = finding()  # High, papers 111 and 222


def moderate(pmids: tuple[str, ...]) -> object:
    other = finding(pmids)
    return other.model_copy(update={"finding_id": "f2", "outcome": "BMI", "grade": "Moderate"})


def test_grade_only_sentences_end_with_the_grade() -> None:
    assert grade_only("The evidence graph grades this finding High.")
    assert grade_only("For live birth, the evidence graph grades this finding High.")
    assert not grade_only("The evidence graph grades this finding Moderate that X works.")
    assert not grade_only("However, the evidence graph grades this finding Conflicting, with Y.")
    assert not grade_only("Metformin works.")


def test_without_grade_keeps_the_claim() -> None:
    assert without_grade("The evidence graph grades this finding Moderate that x works.") == (
        "X works."
    )
    assert without_grade("However, the evidence graph grades this finding Low, with Y.") == (
        "However, with Y."
    )
    assert without_grade("Similarly, the evidence graph grades this finding High, and z.") == (
        "Similarly, z."
    )


def test_grade_checks_compare_each_stated_grade_with_its_finding() -> None:
    answer = (
        "The evidence graph grades this finding High [PMID:111] [PMID:222]. "
        "The evidence graph grades this finding Low that BMI falls [PMID:333]. "
        "The evidence graph grades this finding Moderate. "
        "Metformin helps [PMID:111]."
    )
    graph = response(answer, pipeline="graph", findings=[GRADED, moderate(("333",))])

    checks = grade_checks(graph)

    assert [(c.stated, c.finding, c.actual, c.matched) for c in checks] == [
        ("High", "Metformin -> Hirsutism vs Oral contraceptives", "High", True),
        ("Low", "Metformin -> BMI vs Oral contraceptives", "Moderate", False),
        ("Moderate", None, None, False),
    ]
    assert [c.resolved for c in checks] == [True, True, False]


def test_a_tie_between_findings_matches_if_either_has_the_grade() -> None:
    answer = "The evidence graph grades this finding Moderate [PMID:111]."
    graph = response(answer, pipeline="graph", findings=[GRADED, moderate(("111",))])

    (check,) = grade_checks(graph)

    assert check.matched and check.actual == "Moderate"


def test_each_citation_group_is_judged_with_the_clause_it_follows() -> None:
    answer = (
        "A meta-analysis found that metformin helps manage metabolic features [PMID:1], and "
        "another observed lower fasting glucose with metformin than placebo [PMID:2] [PMID:3]. "
        "Metformin lowered insulin [PMID:4] compared with COCP. Uncited closing remark."
    )

    clauses = cited_clauses(answer)

    assert [(c.text, c.pmids) for c in clauses] == [
        ("A meta-analysis found that metformin helps manage metabolic features", ["1"]),
        ("and another observed lower fasting glucose with metformin than placebo", ["2", "3"]),
        ("Metformin lowered insulin compared with COCP.", ["4"]),
    ]
    assert clauses[1].sentence.startswith("A meta-analysis found") and "[PMID" not in (
        clauses[1].sentence
    )


def test_tags_after_a_full_stop_still_belong_to_the_last_clause() -> None:
    clauses = cited_clauses("Letrozole raised ovulation [PMID:1]. [PMID:2] Next sentence [PMID:3].")

    assert [(c.text, c.pmids) for c in clauses] == [
        ("Letrozole raised ovulation", ["1", "2"]),
        ("Next sentence", ["3"]),
    ]


def test_other_grade_wordings_count_as_graph_grades() -> None:
    assert grade_only("When comparing metformin to COCP, the findings were graded as Conflicting.")
    assert grade_only("This finding is graded High.")
    assert GRADE_STATEMENT.findall("The evidence graph grades this finding as High for both") == [
        "High"
    ]
    # A study's own quality rating is not a graph grade.
    assert not GRADE_STATEMENT.search("The evidence was graded as low quality.")
    assert not GRADE_STATEMENT.search("graded as Low-certainty evidence")


def test_a_grade_wrapping_a_claim_keeps_the_claim() -> None:
    sentence = (
        "The evidence graph grades the finding that metformin improves insulin resistance"
        " as Moderate."
    )

    assert GRADE_STATEMENT.findall(sentence) == ["Moderate"]
    assert not grade_only(sentence)
    assert without_grade(sentence) == "Metformin improves insulin resistance."
