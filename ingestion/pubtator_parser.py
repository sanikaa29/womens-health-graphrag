import json
from collections import Counter
from typing import Any

from pydantic import BaseModel

MISSING_IDENTIFIERS = frozenset({"", "-"})
WRAPPER_KEYS = ("PubTator3", "documents")


class Entity(BaseModel):
    identifier: str
    type: str
    name: str
    concept_name: str | None
    mentions: list[str]
    count: int
    in_title: bool


class Relation(BaseModel):
    type: str
    entity1: str
    entity2: str
    score: float | None


class PaperAnnotations(BaseModel):
    pmid: str
    entities: list[Entity]
    relations: list[Relation]
    skipped: int


class _EntityGroup:
    def __init__(self, identifier: str, entity_type: str) -> None:
        self.identifier = identifier
        self.type = entity_type
        self.mentions: Counter[str] = Counter()
        self.concept_name: str | None = None
        self.count = 0
        self.in_title = False

    def add(self, text: str, concept_name: str | None, in_title: bool) -> None:
        self.count += 1
        if text:
            self.mentions[text] += 1
        if self.concept_name is None and concept_name:
            self.concept_name = concept_name
        self.in_title = self.in_title or in_title

    def to_entity(self) -> Entity:
        # most_common is stable, so ties keep the order mentions were first seen.
        ranked = [text for text, _ in self.mentions.most_common()]
        return Entity(
            identifier=self.identifier,
            type=self.type,
            name=ranked[0] if ranked else self.concept_name or self.identifier,
            concept_name=self.concept_name,
            mentions=ranked,
            count=self.count,
            in_title=self.in_title,
        )


def documents(payload: Any) -> list[dict[str, Any]]:
    """Documents from either a plain list or a wrapper object such as {"PubTator3": [...]}."""
    if isinstance(payload, list):
        return [doc for doc in payload if isinstance(doc, dict)]
    if isinstance(payload, dict):
        for key in WRAPPER_KEYS:
            if isinstance(payload.get(key), list):
                return [doc for doc in payload[key] if isinstance(doc, dict)]
        if "passages" in payload:
            return [payload]
    raise ValueError("unrecognized PubTator3 response: expected a list or a wrapper object")


def _clean(text: Any) -> str:
    return " ".join(str(text).split()) if text is not None else ""


def _role_identifier(role: Any) -> str:
    if isinstance(role, dict):
        return _clean(role.get("identifier"))
    return _clean(role)


def _score(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_document(document: dict[str, Any]) -> PaperAnnotations:
    pmid = _clean(document.get("pmid") or document.get("id"))
    groups: dict[tuple[str, str], _EntityGroup] = {}
    skipped = 0

    for passage in document.get("passages", []):
        in_title = str(passage.get("infons", {}).get("type", "")).startswith("title")
        for annotation in passage.get("annotations", []):
            infons = annotation.get("infons", {})
            identifier = _clean(infons.get("identifier"))
            if identifier in MISSING_IDENTIFIERS:
                skipped += 1
                continue
            entity_type = _clean(infons.get("type"))
            # Gene and species identifiers are bare numbers, so the type is part of the key.
            key = (entity_type, identifier)
            if key not in groups:
                groups[key] = _EntityGroup(identifier, entity_type)
            groups[key].add(
                _clean(annotation.get("text")), _clean(infons.get("name")) or None, in_title
            )

    relations = []
    for relation in document.get("relations", []):
        infons = relation.get("infons", {})
        entity1 = _role_identifier(infons.get("role1"))
        entity2 = _role_identifier(infons.get("role2"))
        if not entity1 or not entity2:
            continue
        relations.append(
            Relation(
                type=_clean(infons.get("type")),
                entity1=entity1,
                entity2=entity2,
                score=_score(infons.get("score")),
            )
        )

    return PaperAnnotations(
        pmid=pmid,
        entities=[group.to_entity() for group in groups.values()],
        relations=relations,
        skipped=skipped,
    )


def parse_export(content: bytes | str) -> dict[str, PaperAnnotations]:
    """Annotations keyed by PMID. PubTator3 may return documents in any order."""
    parsed = [parse_document(doc) for doc in documents(json.loads(content))]
    return {paper.pmid: paper for paper in parsed if paper.pmid}
