from pathlib import Path

import pytest

from backend.config import (
    CLAIM_CORRECTIONS_PATH,
    ClaimCorrection,
    ClaimCorrections,
    ClaimDrop,
    load_claim_corrections,
)
from backend.graph.corrections import apply_corrections, correction_lines
from ingestion.s07_build_graph import BuildResult, format_summary
from tests.test_build_graph import SUMMARY
from tests.test_graph_loader import make_claim


def corrections(*fixes: ClaimCorrection, drops: tuple[str, ...] = ()) -> ClaimCorrections:
    return ClaimCorrections(
        corrections=list(fixes),
        drops=[ClaimDrop(claim_id=claim_id, reason="not a finding") for claim_id in drops],
    )


def fix(
    claim_id: str = "1:c0", field: str = "direction", value: object = "worsens"
) -> ClaimCorrection:
    return ClaimCorrection(claim_id=claim_id, field=field, value=value, reason="paper says so")  # type: ignore[arg-type]


def test_a_correction_changes_only_its_claim_and_field() -> None:
    claims = [make_claim("1"), make_claim("2")]

    corrected, results = apply_corrections(claims, corrections(fix()))

    assert corrected[0].direction == "worsens"
    assert corrected[0].model_dump(exclude={"direction"}) == claims[0].model_dump(
        exclude={"direction"}
    )
    assert corrected[1] == claims[1]
    assert claims[0].direction == "improves"  # the input is not changed
    [result] = results
    assert (result.applied, result.old, result.new) == (True, "improves", "worsens")


def test_a_correction_for_a_missing_claim_is_reported_not_applied() -> None:
    claims = [make_claim("1")]

    corrected, [result] = apply_corrections(claims, corrections(fix("9:c4")))

    assert corrected == claims
    assert not result.applied and result.note == "claim not in this build"


def test_a_direction_that_does_not_fit_the_claim_type_is_an_error() -> None:
    with pytest.raises(ValueError, match="'increased_risk' is not a direction of a treatment"):
        apply_corrections([make_claim("1")], corrections(fix(value="increased_risk")))


def test_a_dropped_claim_leaves_the_build() -> None:
    claims = [make_claim("1"), make_claim("2")]

    corrected, results = apply_corrections(claims, corrections(drops=("1:c0", "9:c4")))

    assert corrected == [claims[1]]
    assert [(r.claim_id, r.field, r.applied, r.note) for r in results] == [
        ("1:c0", "drop", True, ""),
        ("9:c4", "drop", False, "claim not in this build"),
    ]


def test_type_and_direction_are_corrected_together() -> None:
    claim = make_claim("1").model_copy(update={"claim_type": "association"})
    claim = claim.model_copy(update={"direction": "increased_risk"})
    fixes = corrections(fix(field="claim_type", value="treatment_effect"), fix(value="improves"))

    [corrected], results = apply_corrections([claim], fixes)

    assert (corrected.claim_type, corrected.direction) == ("treatment_effect", "improves")
    assert [(r.field, r.old, r.new) for r in results] == [
        ("claim_type", "association", "treatment_effect"),
        ("direction", "increased_risk", "improves"),
    ]
    # The type alone would leave a direction that does not fit it.
    with pytest.raises(ValueError, match="'increased_risk' is not a direction of a treatment"):
        apply_corrections([claim], corrections(fix(field="claim_type", value="treatment_effect")))


def test_the_build_summary_lists_each_correction() -> None:
    _, results = apply_corrections(
        [make_claim("1"), make_claim("2")], corrections(fix(), fix("9:c4"), drops=("2:c0",))
    )
    # Listed even when the load is skipped, since the corrections are part of what was built.
    result = BuildResult(
        skipped=True, counts=None, claims_skipped={}, seconds=1.0, corrections=results
    )

    text = format_summary(result, SUMMARY)

    assert "Claim corrections: 2 applied, 1 not applied" in text
    assert "  2:c0: dropped; not a finding" in text
    assert "  1:c0: direction 'improves' -> 'worsens'; paper says so" in text
    assert "  9:c4: direction -> 'worsens' (claim not in this build); paper says so" in text
    assert correction_lines([]) == ["Claim corrections: 0 applied, 0 not applied"]


def test_a_claim_corrected_twice_in_the_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "corrections.yaml"
    entry = "  - {claim_id: '1:c0', field: direction, value: worsens, reason: r}\n"
    path.write_text("corrections:\n" + entry + entry)

    with pytest.raises(ValueError, match="corrected more than once: 1:c0 direction"):
        load_claim_corrections(path)


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        (
            "drops:\n  - {claim_id: '1:c0', reason: r}\n  - {claim_id: '1:c0', reason: r}\n",
            "dropped more than once: 1:c0",
        ),
        (
            "drops:\n  - {claim_id: '1:c0', reason: r}\ncorrections:\n"
            "  - {claim_id: '1:c0', field: direction, value: worsens, reason: r}\n",
            "both dropped and corrected: 1:c0",
        ),
    ],
)
def test_contradictory_drops_are_rejected(tmp_path: Path, entries: str, message: str) -> None:
    path = tmp_path / "corrections.yaml"
    path.write_text(entries)

    with pytest.raises(ValueError, match=message):
        load_claim_corrections(path)


def test_the_reviewed_corrections_file_loads() -> None:
    loaded = load_claim_corrections(CLAIM_CORRECTIONS_PATH)

    assert [d.claim_id for d in loaded.drops] == ["40381996:c0"]
    assert [(c.claim_id, c.field, c.value) for c in loaded.corrections] == [
        ("31087796:c3", "direction", "improves"),
        ("28732568:c5", "claim_type", "treatment_effect"),
        ("28732568:c5", "direction", "improves"),
    ]
