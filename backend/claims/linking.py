import re
from collections.abc import Sequence
from typing import NamedTuple

from backend.claims.models import EntityLink
from backend.retrieval.records import StoredEntity

# PubTator3 tags words such as "women" and "patients" as human Species mentions, which would
# link almost every subject and outcome to the same concept.
EXCLUDED_TYPES = frozenset({"Species"})


class _Candidate(NamedTuple):
    pattern: re.Pattern[str]
    length: int
    entity: StoredEntity


class EntityLinker:
    """Links free text to the paper's PubTator3 entity whose mention appears in it as a whole
    phrase, ignoring case; the longest such mention wins, then the most frequent entity, then
    the identifier, so that ties resolve the same way on every run."""

    def __init__(self, entities: Sequence[StoredEntity]) -> None:
        self._candidates: list[_Candidate] = []
        for entity in entities:
            if entity.type in EXCLUDED_TYPES:
                continue
            mentions = {m.strip() for m in (*entity.mentions, entity.name) if m.strip()}
            for mention in mentions:
                # Lookarounds instead of \b so that mentions starting or ending with a symbol,
                # such as "IL-6" or "17-OHP", still match only as whole words.
                pattern = re.compile(rf"(?<!\w){re.escape(mention)}(?!\w)", re.IGNORECASE)
                self._candidates.append(_Candidate(pattern, len(mention), entity))

    def match(self, text: str | None) -> StoredEntity | None:
        if not text:
            return None
        matches = [c for c in self._candidates if c.pattern.search(text)]
        if not matches:
            return None
        return max(matches, key=lambda c: (c.length, c.entity.count, c.entity.identifier)).entity

    def link(self, text: str | None) -> EntityLink | None:
        entity = self.match(text)
        if entity is None:
            return None
        return EntityLink(identifier=entity.identifier, concept_name=entity.concept_name)
