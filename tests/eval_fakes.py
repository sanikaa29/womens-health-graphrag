import json
from typing import Any

from backend.evaluation.dataset import EvalQuestion
from backend.llm import LLMResult
from backend.pipelines.schemas import (
    Citation,
    FindingOut,
    FindingPaper,
    ModelNames,
    PipelineTimings,
    QueryResponse,
    Usage,
)
from tests.test_vector_rag import TIMINGS, chunk


def question(qid: str = "q01", type_: str = "fact", **fields: Any) -> EvalQuestion:
    values: dict[str, Any] = {
        "id": qid,
        "question": f"Question {qid}?",
        "type": type_,
        "source": "independent",
        "reference": "Metformin helps [PMID:111]. It is safe [PMID:222].",
        "key_pmids": ["111", "222"],
    }
    if type_ == "contested":
        values |= {"side_a_pmids": ["111"], "side_b_pmids": ["222"]}
    if type_ == "unanswerable":
        values |= {
            "reference": "The indexed research does not contain evidence on this question.",
            "key_pmids": [],
            "coverage": {"terms": ["glaucoma"]},
        }
    values.update(fields)
    return EvalQuestion.model_validate(values)


def citation(pmid: str) -> Citation:
    return Citation(
        pmid=pmid,
        title=f"Title {pmid}",
        year=2020,
        study_type="Meta-Analysis",
        journal="Journal",
        url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
    )


def finding(pmids: tuple[str, ...] = ("111", "222")) -> FindingOut:
    return FindingOut(
        finding_id="f1",
        subject="Metformin",
        outcome="Hirsutism",
        comparator="Oral contraceptives",
        claim_type="treatment_effect",
        grade="High",
        agreement=1.0,
        direction=0,
        supporting=[
            FindingPaper(
                pmid=p, study_type="Meta-Analysis", year=2020, stance=0, quote=f"Quote {p}."
            )
            for p in pmids
        ],
        contradicting=[],
        mixed=[],
    )


def response(
    answer: str = "Metformin helps [PMID:111]. It is safe [PMID:222].",
    *,
    pipeline: str = "vector",
    route: str | None = None,
    cited: tuple[str, ...] = ("111", "222"),
    insufficient: bool = False,
    findings: list[FindingOut] | None = None,
    total_ms: float = 1000.0,
    tokens: tuple[int, int] = (100, 20),
) -> QueryResponse:
    return QueryResponse(
        trace_id="t",
        pipeline=pipeline,
        question="Question?",
        condition="pcos",
        answer=answer,
        citations=[citation(p) for p in cited],
        sources=[chunk("111", 1), chunk("222", 2), chunk("333", 3, low=True)],
        insufficient_evidence=insufficient,
        warnings=[],
        timings=PipelineTimings(
            retrieval_ms=500, generation_ms=400, total_ms=total_ms, retrieval=TIMINGS
        ),
        usage=Usage(input_tokens=tokens[0], output_tokens=tokens[1]),
        finish_reason="STOP",
        prompt_version="answer_v1",
        models=ModelNames(query_encoder="qe", reranker="rr", llm="gemini"),
        findings=findings,
        route=route,
    )


class FakeJudgeClient:
    """Answers each judge call with the next queued JSON reply, or a default per schema."""

    model = "fake-judge"

    def __init__(
        self,
        replies: list[dict[str, Any] | str] | None = None,
        input_tokens: int = 10,
        finish_reason: str = "stop",
    ) -> None:
        self.replies = list(replies or [])
        self.prompts: list[str] = []
        self.limits: list[int] = []
        self.input_tokens = input_tokens
        self.finish_reason = finish_reason

    def generate(
        self,
        system: str,
        prompt: str,
        *,
        json_schema: dict[str, Any] | None = None,
        max_output_tokens: int = 1024,
    ) -> LLMResult:
        self.prompts.append(prompt)
        self.limits.append(max_output_tokens)
        if self.replies:
            reply = self.replies.pop(0)
            text = reply if isinstance(reply, str) else json.dumps(reply)
        else:
            text = json.dumps({"supported": True, "reason": "stated"})
        return LLMResult(
            text=text,
            input_tokens=self.input_tokens,
            output_tokens=5,
            model=self.model,
            latency_ms=50.0,
            finish_reason=self.finish_reason,
            cost_usd=0.0,
        )
