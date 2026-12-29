from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from backend.claims.models import DIRECTIONS, Claim
from backend.config import ClaimCorrections

DROP = "drop"


class CorrectionResult(BaseModel):
    """One reviewed correction or drop; a drop has the field "drop" and no values."""

    claim_id: str
    field: str
    old: Any = None
    new: Any = None
    reason: str
    applied: bool
    note: str = ""


def apply_corrections(
    claims: Sequence[Claim], corrections: ClaimCorrections
) -> tuple[list[Claim], list[CorrectionResult]]:
    """Claims with the reviewed drops and corrections applied, and what happened to each. One
    whose claim is not in this build is reported rather than applied, so a later re-extraction
    cannot silently lose it. A claim's direction is checked against its type once all of its
    corrections are applied, so both can be corrected together; a mismatch is an error."""
    present = {claim.claim_id for claim in claims}
    results = [
        CorrectionResult(
            claim_id=drop.claim_id,
            field=DROP,
            reason=drop.reason,
            applied=drop.claim_id in present,
            note="" if drop.claim_id in present else "claim not in this build",
        )
        for drop in corrections.drops
    ]
    dropped = {drop.claim_id for drop in corrections.drops}
    corrected = [claim for claim in claims if claim.claim_id not in dropped]
    position = {claim.claim_id: index for index, claim in enumerate(corrected)}
    changed: dict[str, dict[str, Any]] = {}
    for fix in corrections.corrections:
        index = position.get(fix.claim_id)
        if index is None:
            results.append(
                CorrectionResult(
                    claim_id=fix.claim_id,
                    field=fix.field,
                    new=fix.value,
                    reason=fix.reason,
                    applied=False,
                    note="claim not in this build",
                )
            )
            continue
        values = changed.setdefault(fix.claim_id, corrected[index].model_dump())
        old = values[fix.field]
        values[fix.field] = fix.value
        results.append(
            CorrectionResult(
                claim_id=fix.claim_id,
                field=fix.field,
                old=old,
                new=fix.value,
                reason=fix.reason,
                applied=True,
                note="" if old != fix.value else "already had this value",
            )
        )
    for claim_id, values in changed.items():
        claim = Claim.model_validate(values)
        if claim.direction not in DIRECTIONS[claim.claim_type]:
            raise ValueError(
                f"correction for {claim_id}: {claim.direction!r} is not a direction of a "
                f"{claim.claim_type} claim"
            )
        corrected[position[claim_id]] = claim
    return corrected, results


def correction_lines(results: Sequence[CorrectionResult]) -> list[str]:
    applied = sum(r.applied for r in results)
    lines = [f"Claim corrections: {applied} applied, {len(results) - applied} not applied"]
    for r in results:
        if r.field == DROP:
            change = "dropped" if r.applied else "drop"
        elif r.applied:
            change = f"{r.field} {r.old!r} -> {r.new!r}"
        else:
            change = f"{r.field} -> {r.new!r}"
        note = f" ({r.note})" if r.note else ""
        lines.append(f"  {r.claim_id}: {change}{note}; {r.reason}")
    return lines
