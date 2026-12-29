import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel

from backend.config import PROCESSED_DIR, Settings, get_settings
from backend.evaluation.dataset import CITATION, EVAL_QUESTIONS, EvalQuestion, load_eval_questions
from backend.evaluation.judge import CitationVerdict, JudgeError
from backend.evaluation.metrics import CitedSentence, split_sentences
from backend.prompts.loader import load_prompt
from backend.retrieval.chunk_store import ChunkStore
from backend.retrieval.retriever import RetrievalResult

logger = logging.getLogger(__name__)

REFERENCE_PROMPT_VERSION = "v1"

Retrieve = Callable[[str, str], RetrievalResult]
Check = Callable[[str, str], CitationVerdict]
Verdicts = dict[tuple[str, int], CitationVerdict]


class ReferenceCheck(BaseModel):
    """Field order matters: the judge quotes and compares before it gives a verdict."""

    evidence: str
    differences: str
    supported: bool
    reason: str


def abstracts_text(store: ChunkStore, pmids: Sequence[str]) -> str | None:
    parts = []
    for pmid in pmids:
        paper = store.get_paper(pmid)
        if paper is None:
            return None
        abstract = " ".join(s.text for s in store.get_sentences(pmid))
        parts.append(f"PMID {pmid}: {paper.title}\n{abstract}")
    return "\n\n".join(parts)


def check_sentence(sentence: CitedSentence, store: ChunkStore, check: Check) -> CitationVerdict:
    papers = abstracts_text(store, sentence.pmids)
    if papers is None:
        return CitationVerdict(supported=False, reason="A cited paper is not in the corpus.")
    try:
        return check(sentence.text, papers)
    except JudgeError as failure:
        logger.warning("judge failed: %s", failure)
        return CitationVerdict(supported=False, reason="The judge failed on this sentence.")


def check_references(
    questions: Sequence[EvalQuestion], store: ChunkStore, check: Check
) -> Verdicts:
    """Judge verdicts keyed by question id and sentence number; uncited sentences are skipped."""
    verdicts: Verdicts = {}
    for question in questions:
        for number, sentence in enumerate(split_sentences(question.reference), start=1):
            if sentence.pmids:
                verdicts[question.id, number] = check_sentence(sentence, store, check)
        logger.info("checked %s", question.id)
    return verdicts


def verdict_label(verdict: CitationVerdict) -> str:
    return f"{'supported' if verdict.supported else 'check this'}: {verdict.reason}"


def side_label(question: EvalQuestion, pmid: str) -> str:
    if pmid in question.side_a_pmids:
        return " (side A)"
    if pmid in question.side_b_pmids:
        return " (side B)"
    return ""


def question_section(
    question: EvalQuestion,
    store: ChunkStore,
    retrieve: Retrieve | None,
    verdicts: Verdicts | None = None,
) -> list[str]:
    status = "reviewed" if question.reviewed else "not reviewed"
    lines = [
        f"## {question.id}: {question.question}",
        "",
        f"Type: {question.type}. Source: {question.source}. Status: {status}.",
        "",
        "### Reference",
        "",
    ]
    for number, sentence in enumerate(split_sentences(question.reference), start=1):
        cited = ", ".join(sentence.pmids) or "no citation"
        line = f"{number}. {sentence.text} ({cited})"
        verdict = (verdicts or {}).get((question.id, number))
        if verdict is not None:
            line += f"\n   - Judge, {verdict_label(verdict)}"
        lines.append(line)
    if question.coverage is not None:
        mentions = store.count_papers_mentioning(question.coverage.terms)
        lines += [
            "",
            "### Corpus coverage",
            "",
            f"- Papers mentioning {', '.join(question.coverage.terms)}: {mentions}",
        ]
        if retrieve is not None:
            result = retrieve(question.question, question.condition)
            passing = sum(not c.low_relevance for c in result.chunks)
            scores = [c.rerank_score for c in result.chunks if c.rerank_score is not None]
            lines.append(
                f"- Retrieval: {passing} papers above the threshold of {result.min_score:g}, "
                f"top re-rank score {max(scores):.2f}, insufficient evidence "
                f"{'yes' if result.insufficient_evidence else 'no'}"
                if scores
                else "- Retrieval: no results"
            )
            lines += [f"  - {c.pmid} ({c.rerank_score:.2f}): {c.title}" for c in result.chunks[:3]]
    for pmid in question.key_pmids:
        paper = store.get_paper(pmid)
        lines += ["", f"### PMID {pmid}{side_label(question, pmid)}", ""]
        if paper is None:
            lines.append("Not in the corpus.")
            continue
        abstract = " ".join(s.text for s in store.get_sentences(pmid))
        lines += [f"{paper.title} {paper.study_type}, {paper.year}.", "", abstract]
    lines += [
        "",
        "### Review",
        "",
        "- [ ] Every reference sentence is stated in the abstracts it cites",
        "- [ ] The question is answerable from these abstracts as written"
        if question.answerable
        else "- [ ] The corpus does not cover this question",
    ]
    if question.type == "contested":
        lines.append("- [ ] Side A and side B papers disagree as labelled")
    lines += ["- Notes:", ""]
    return lines


def flagged_section(questions: Sequence[EvalQuestion], verdicts: Verdicts, judge: str) -> list[str]:
    sentences = {
        (q.id, number): sentence
        for q in questions
        for number, sentence in enumerate(split_sentences(q.reference), start=1)
    }
    flagged = [(key, v) for key, v in verdicts.items() if not v.supported]
    lines = [
        "## Sentences to check",
        "",
        f"{judge} judged {len(verdicts)} cited reference sentences against the abstracts they "
        f"cite and flagged {len(flagged)}. This is a pre-check to guide the review; it marks "
        "nothing as reviewed.",
        "",
    ]
    for (question_id, number), verdict in flagged:
        lines.append(
            f"- {question_id} sentence {number}: {sentences[question_id, number].text} "
            f"Reason: {verdict.reason}"
        )
    return [*lines, ""]


def review_markdown(
    questions: Sequence[EvalQuestion],
    store: ChunkStore,
    retrieve: Retrieve | None,
    check: Check | None = None,
    judge: str = "The judge",
) -> str:
    pending = sum(not q.reviewed for q in questions)
    lines = [
        "# Evaluation questions for review",
        "",
        f"{len(questions)} questions, {pending} not yet reviewed. Each section shows the "
        "reference sentence by sentence with the PMIDs it cites, then the full abstract of "
        'every key paper. Set "reviewed": true in eval_questions.jsonl once a question passes.',
        "",
    ]
    verdicts = check_references(questions, store, check) if check is not None else None
    if verdicts is not None:
        lines += flagged_section(questions, verdicts, judge)
    for question in questions:
        lines += question_section(question, store, retrieve, verdicts)
    return "\n".join(lines)


def build_check(settings: Settings) -> tuple[Check, str]:
    from backend.evaluation.judge import build_judge

    judge = build_judge(settings)
    judge.metric = "reference_check"
    prompt = load_prompt("judge_reference", REFERENCE_PROMPT_VERSION)

    def check(sentence: str, papers: str) -> CitationVerdict:
        message = f"{prompt.text}\n\nSentence:\n{sentence}\n\nCited abstracts:\n{papers}"
        result = judge.generate(message, ReferenceCheck)
        return CitationVerdict(supported=result.supported, reason=result.reason)

    return check, f"{judge.model} ({prompt.id})"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a review sheet for the eval questions.")
    parser.add_argument("--questions", type=Path, default=EVAL_QUESTIONS)
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR / "pcos" / "eval_review.md")
    parser.add_argument(
        "--no-retrieval", action="store_true", help="skip retrieval for unanswerable questions"
    )
    parser.add_argument(
        "--no-judge", action="store_true", help="skip the local judge check of references"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logger.setLevel(logging.INFO)
    questions = load_eval_questions(args.questions)
    settings = get_settings()
    retrieve: Retrieve | None = None
    if not args.no_retrieval:
        from backend.retrieval.retriever import build_retriever

        retriever = build_retriever(settings)

        def retrieve(question: str, condition: str) -> RetrievalResult:
            return retriever.retrieve(question, condition)

    check: Check | None = None
    judge_name = "The judge"
    if not args.no_judge:
        check, judge_name = build_check(settings)

    with ChunkStore(PROCESSED_DIR / "pcos" / "chunk_store.sqlite") as store:
        text = review_markdown(questions, store, retrieve, check, judge_name)
    args.out.write_text(text + "\n", encoding="utf-8")
    cited = sum(len(CITATION.findall(q.reference)) for q in questions)
    print(f"Wrote {args.out}: {len(questions)} questions, {cited} citations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
