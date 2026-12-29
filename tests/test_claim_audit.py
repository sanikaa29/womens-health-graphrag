from backend.claims.models import Claim
from backend.evaluation.judge import JudgeError, OllamaJudge
from backend.graph.corrections import CorrectionResult
from backend.prompts.loader import load_prompt
from scripts.claim_audit import (
    ClaimVerdict,
    audit,
    audit_markdown,
    claim_message,
    hand_check_sample,
    sample_claims,
)
from tests.eval_fakes import FakeJudgeClient
from tests.test_graph_loader import make_claim


def claims() -> list[Claim]:
    return [make_claim(str(n)) for n in range(1, 21)]


def test_the_sample_depends_on_the_seed_not_the_read_order() -> None:
    first = sample_claims(claims(), 5, seed=51)

    assert first == sample_claims(list(reversed(claims())), 5, seed=51)
    assert first != sample_claims(claims(), 5, seed=52)
    assert len(sample_claims(claims(), 50, seed=51)) == 20


def test_the_judge_sees_the_quote_and_every_judged_field() -> None:
    client = FakeJudgeClient(
        [{"reason": "matches", "direction_matches": True, "significance_matches": True}]
    )
    prompt = load_prompt("judge_claim", "v1")

    verdict = OllamaJudge(client).generate(claim_message(prompt, make_claim("1")), ClaimVerdict)

    assert verdict.direction_matches
    sent = client.prompts[0]
    assert "Quote: Metformin reduced insulin resistance" in sent
    assert "Direction: improves" in sent and "Significant: " in sent


def test_flagged_claims_come_first_with_the_agreement_rates() -> None:
    def check(claim: Claim) -> ClaimVerdict:
        if claim.pmid == "2":
            return ClaimVerdict(
                reason="the quote says worse", direction_matches=False, significance_matches=True
            )
        if claim.pmid == "3":
            raise JudgeError("bad JSON")
        return ClaimVerdict(reason="fits", direction_matches=True, significance_matches=True)

    rows = audit(claims()[:4], check, corrected=frozenset({"2:c0"}))
    text = audit_markdown(rows, "qwen3:8b (judge_claim_v1)", seed=51, total=9144)

    assert "from the 9,144 extracted claims" in text
    assert "- Direction and significance both agree: 2 of 4 (50%)" in text
    assert "- Direction agrees: 2 of 3 (67%)" in text
    assert "- Judge failures: 1" in text
    assert text.index("## Flagged claims (2)") < text.index("### 2:c0")
    assert "- Flag: direction questioned (already corrected)" in text
    assert "- Flag: judge failed: bad JSON" in text
    assert text.index("### 3:c0") < text.index("## Claims the judge agreed with (2)")
    assert "- 1:c0: " in text.split("## Claims the judge agreed with")[1]


def test_agreed_claims_are_sampled_for_a_hand_check_and_drops_listed() -> None:
    def check(claim: Claim) -> ClaimVerdict:
        agrees = claim.pmid != "2"
        return ClaimVerdict(reason="r", direction_matches=agrees, significance_matches=True)

    rows = audit(claims()[:6], check, corrected=frozenset())
    drop = CorrectionResult(claim_id="7:c0", field="drop", reason="not a finding", applied=True)

    text = audit_markdown(rows, "judge", seed=51, total=20, dropped=[drop], hand_check=3)

    chosen = hand_check_sample(rows, 3, seed=51)
    assert len(chosen) == 3 and all(r.agrees for r in chosen)
    assert chosen == hand_check_sample(list(reversed(rows)), 3, seed=51)
    assert "## Dropped after review (1)\n\n- 7:c0: not a finding" in text
    section = text.split("## Hand check of claims the judge agreed with (3)")[1]
    section = section.split("## Claims the judge agreed with")[0]
    assert section.count("- [ ] The claim is correct") == 3
    assert f"### {chosen[0].claim.claim_id}: " in section and "- Quote: " in section
