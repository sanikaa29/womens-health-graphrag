import logging
import re
import string
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Literal, NamedTuple, Protocol

import numpy as np
from pydantic import BaseModel

from backend.config import ConceptOverrides, NormalizationConfig
from backend.graph.keys import ENTITY_PREFIX, TEXT_PREFIX, entity_key, normalize_text, text_key
from backend.retrieval.records import StoredEntity

logger = logging.getLogger(__name__)

TEXT_CONCEPT_TYPE = "Text"
# Arm labels such as "combined" or "intervention group" mean something different in every
# paper, so they are keyed by paper and never merged.
LABEL_CONCEPT_TYPE = "Label"
# Species mentions ("women", "patients") and chromosome or region numbers never name what a
# claim is about.
LINK_EXCLUDED_TYPES = frozenset({"Species", "Chromosome", "GenomicRegion"})
# A hormone or metabolite named in a claim is the substance, even where PubTator3 also tags
# the gene that encodes it.
PREFERRED_OVER_GENE = frozenset({"Chemical", "Disease"})
NEVER_MERGED_TYPES = frozenset({"Variant", LABEL_CONCEPT_TYPE})

_TOKEN = re.compile(r"[^\W_]+|%")
_EDGE = string.punctuation + "\u2018\u2019\u201c\u201d\u2013\u2014"
_BRACKETED = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
_NEGATED = re.compile(r"(?<!\w)non[\s-]?$", re.IGNORECASE)
# Subjects that combine treatments ("spironolactone plus metformin", "metformin+OC"). Commas
# and slashes are left out: they also appear in doses ("1500 mg/day") and in lists of outcomes.
_COMBINATION = re.compile(r"\+|±|&|\bplus\b|\band\b|\bcombin\w*", re.IGNORECASE)
# Names that join several concepts never merge with a single one.
_COMPOUND = re.compile(r"\band\b|\bor\b|\bvs\.?\b|\bversus\b|\bratio\b|[,;/+]", re.IGNORECASE)
_CONNECTORS = frozenset({"of", "the", "and", "in", "for", "to", "a", "an", "with", "by", "on"})
_PARENTHETICAL = re.compile(r"\s\(([^()]+)\)")


class ConceptRef(NamedTuple):
    key: str
    name: str
    type: str
    identifier: str | None


def text_concept(text: str) -> ConceptRef:
    return ConceptRef(
        key=text_key(text), name=text.strip(), type=TEXT_CONCEPT_TYPE, identifier=None
    )


def label_concept(pmid: str, text: str) -> ConceptRef:
    """A generic arm label, keyed by the paper that uses it."""
    label = normalize_text(text) or " ".join(text.lower().split())
    return ConceptRef(
        key=f"{TEXT_PREFIX}:{pmid}:{label}",
        name=text.strip(),
        type=LABEL_CONCEPT_TYPE,
        identifier=None,
    )


def entity_concept(entity: StoredEntity) -> ConceptRef:
    return ConceptRef(
        key=entity_key(entity.type, entity.identifier),
        name=entity.concept_name or entity.name,
        type=entity.type,
        identifier=entity.identifier,
    )


def singular(word: str) -> str:
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def content_words(text: str, filler: frozenset[str]) -> frozenset[str]:
    """Lowercase singular words of a name, without filler words. Filler is dropped only as a
    whole word, so "HADS-A" keeps its "a" and stays apart from "HADS-T"."""
    words: list[str] = []
    for raw in text.lower().split():
        word = raw.strip(_EDGE)
        if not word or singular(word) in filler:
            continue
        words.extend(singular(token) for token in _TOKEN.findall(word))
    return frozenset(words)


def is_combination(text: str) -> bool:
    return bool(_COMBINATION.search(_BRACKETED.sub(" ", text)))


def is_compound(name: str) -> bool:
    return bool(_COMPOUND.search(name))


class _Mention(NamedTuple):
    start: int
    end: int
    length: int
    entity: StoredEntity


def _rank(mention: _Mention) -> tuple[int, int, str]:
    # The same order as the claim extractor's linker: longest mention, most frequent entity,
    # then identifier.
    return (mention.length, mention.entity.count, mention.entity.identifier)


class ConceptResolver:
    """Resolves the text of a claim's subject, outcome or comparator to one of the paper's
    PubTator3 entities, or to a text concept. A generic arm label is a concept of the paper
    alone; mentions after "non" do not count; a combination of treatments is its own text
    concept; a text listed as a text concept is never linked; a gene stands only when nothing
    but filler words follows its mention, so "insulin levels" is insulin and "insulin
    sensitivity" is not."""

    def __init__(
        self,
        entities: Sequence[StoredEntity],
        filler: frozenset[str],
        *,
        pmid: str = "",
        generic_labels: Iterable[str] = (),
        text_concepts: Iterable[str] = (),
    ) -> None:
        self._filler = filler
        self._pmid = pmid
        self._labels = {content_words(label, filler) for label in generic_labels}
        self._texts = {content_words(text, filler) for text in text_concepts}
        self._patterns: list[tuple[re.Pattern[str], int, StoredEntity]] = []
        for entity in entities:
            if entity.type in LINK_EXCLUDED_TYPES:
                continue
            for mention in {m.strip() for m in (*entity.mentions, entity.name) if m.strip()}:
                pattern = re.compile(rf"(?<!\w){re.escape(mention)}(?!\w)", re.IGNORECASE)
                self._patterns.append((pattern, len(mention), entity))

    def _mentions(self, text: str) -> list[_Mention]:
        found: list[_Mention] = []
        for pattern, length, entity in self._patterns:
            for match in pattern.finditer(text):
                if not _NEGATED.search(text[: match.start()]):
                    found.append(_Mention(match.start(), match.end(), length, entity))
        return found

    def _heads(self, text: str, mention: _Mention) -> bool:
        trailing = _BRACKETED.sub(" ", text[mention.end :])
        return not content_words(trailing, self._filler)

    def is_generic_label(self, text: str) -> bool:
        """Labels are compared by content words, so "Combined groups" and "the combination"
        match "combined" and "combination"; a label of filler words alone, such as "treatment
        group", matches any text of filler words alone."""
        return content_words(text, self._filler) in self._labels

    def resolve(self, text: str, *, combination_is_text: bool = False) -> ConceptRef:
        if self.is_generic_label(text):
            return label_concept(self._pmid, text)
        if combination_is_text and is_combination(text):
            return text_concept(text)
        if content_words(text, self._filler) in self._texts:
            return text_concept(text)
        mentions = self._mentions(text)
        if not mentions:
            return text_concept(text)
        best = max(mentions, key=_rank)
        if best.entity.type == "Gene":
            preferred = [m for m in mentions if m.entity.type in PREFERRED_OVER_GENE]
            if preferred:
                best = max(preferred, key=_rank)
            elif not self._heads(text, best):
                return text_concept(text)
        return entity_concept(best.entity)


def is_inactive_comparator(text: str | None, config: NormalizationConfig) -> bool:
    """Placebo, no treatment, baseline and the like, as opposed to another treatment."""
    if text is None or not text.strip():
        return True
    lowered = " ".join(text.lower().split())
    first = _TOKEN.search(lowered)
    if first is not None and first.group() in config.inactive_prefixes:
        return True
    remaining = lowered
    for term in sorted(config.inactive_comparators, key=len, reverse=True):
        remaining = re.sub(rf"(?<!\w){re.escape(term.lower())}s?(?!\w)", " ", remaining)
    ignored = frozenset(config.filler_words) | {singular(q) for q in config.comparator_qualifiers}
    return not content_words(remaining, ignored)


def name_forms(name: str) -> list[str]:
    """A name and its variants without a parenthetical. The parenthetical itself is a variant
    only when it abbreviates everything before it: "luteinizing hormone (LH) level" is also
    "LH level", but "male body mass index (BMI)" is not "BMI"."""
    forms = [name]
    match = _PARENTHETICAL.search(name)
    if match is not None:
        prefix, inner, rest = name[: match.start()], match.group(1), name[match.end() :]
        forms.append(" ".join(f"{prefix} {rest}".split()))
        if is_abbreviation(inner, prefix):
            forms.append(" ".join(f"{inner} {rest}".split()))
    return forms


def is_abbreviation(short: str, long: str) -> bool:
    """Whether a single-word short form abbreviates a phrase: its letters appear in order in
    the phrase, it starts with the phrase's first letter, and the initials of all words but
    at most one appear in it in order ("HOMA-IR" for homeostatic model assessment of insulin
    resistance, but not "TO" for "these disorders")."""
    letters = re.sub(r"[\W_]", "", short.lower())
    if len(short.split()) != 1 or not 2 <= len(letters) <= 10:
        return False
    words = [w for w in _TOKEN.findall(long.lower()) if w not in _CONNECTORS and w != "%"]
    if len(words) < 2 or letters[0] != words[0][0]:
        return False
    joined, position = " ".join(words), 0
    for letter in letters:
        position = joined.find(letter, position)
        if position < 0:
            return False
        position += 1
    covered, next_letter = 0, 0
    for word in words:
        found = letters.find(word[0], next_letter)
        if found >= 0:
            covered, next_letter = covered + 1, found + 1
    return covered >= 2 and covered >= len(words) - 1


def is_synonym(mention: str, name: str, filler: frozenset[str]) -> bool:
    """Whether a PubTator3 mention can stand for its concept when concepts are compared: it
    has the concept name's content words, or abbreviates it or is abbreviated by it. Other
    mentions are too loose, as when "weight" is tagged as Weight Loss or "androgens" as
    Virilism."""
    words = content_words(mention, filler)
    return bool(words) and (
        words == content_words(name, filler)
        or is_abbreviation(mention, name)
        or is_abbreviation(name, mention)
    )


MergeSource = Literal["auto", "override"]


class Merge(BaseModel):
    canonical: str
    members: list[str]
    source: MergeSource


class ConceptMap(BaseModel):
    """The canonical concept of every claim concept. Concepts that only overrides name and
    the data does not hold yet are in added."""

    canonical: dict[str, str]
    merges: list[Merge]
    added: list[ConceptRef]

    def of(self, key: str) -> str:
        return self.canonical.get(key, key)

    def source(self, key: str) -> MergeSource | None:
        for merge in self.merges:
            if key in merge.members and key != merge.canonical:
                return merge.source
        return None


class _Named(NamedTuple):
    ref: ConceptRef
    forms: tuple[str, ...]
    words: tuple[frozenset[str], ...]


def _relation(a: _Named, b: _Named) -> Literal["same", "clash", "none"]:
    """Same when some pair of their names has the same content words; a clash when names
    share words but differ, as insulin and insulin resistance do."""
    if any(x == y for x in a.words for y in b.words):
        return "same"
    if any(x & y for x in a.words for y in b.words):
        return "clash"
    return "none"


def _abbreviates(a: _Named, b: _Named) -> bool:
    return any(
        is_abbreviation(x, y) or is_abbreviation(y, x)
        for x in a.forms
        for y in b.forms
        if len(x.split()) == 1 or len(y.split()) == 1
    )


class _Cluster:
    def __init__(self, keys: Iterable[str], entities: Iterable[str]) -> None:
        self.keys = list(keys)
        self.entities = set(entities)


def _join(clusters: dict[str, _Cluster], owner: dict[str, str], keep: str, drop: str) -> None:
    kept, dropped = clusters[keep], clusters.pop(drop)
    kept.keys.extend(dropped.keys)
    kept.entities |= dropped.entities
    for key in dropped.keys:
        owner[key] = keep


def _parse_key(key: str, name: str) -> ConceptRef:
    if key.startswith(f"{ENTITY_PREFIX}:"):
        _, entity_type, identifier = key.split(":", 2)
        return ConceptRef(key=key, name=name, type=entity_type, identifier=identifier)
    return ConceptRef(key=key, name=name, type=TEXT_CONCEPT_TYPE, identifier=None)


def normalize_concepts(
    concepts: Sequence[ConceptRef],
    usage: Mapping[str, int],
    mentions: Mapping[str, Iterable[str]],
    embed: Callable[[Sequence[str]], Mapping[str, np.ndarray]],
    config: NormalizationConfig,
    overrides: ConceptOverrides,
) -> ConceptMap:
    """Groups claim concepts that name the same thing. Two concepts link when their names have
    the same content words, or when one is an abbreviation of the other and their embeddings
    (unit vectors from embed) reach the threshold. Linked groups join only if no pair across
    them clashes, no separated pair meets, and at most one side holds entities, so a group
    never chains insulin into insulin resistance or joins two PubTator3 concepts. Override
    merges then join the groups of their members under the canonical they name."""
    filler = frozenset(config.filler_words)
    by_key = {c.key: c for c in concepts}
    added = [
        _parse_key(m.canonical, m.name)
        for m in overrides.merges
        if m.canonical not in by_key and any(k in by_key for k in m.members)
    ]
    by_key.update({c.key: c for c in added})

    named: dict[str, _Named] = {}
    for ref in by_key.values():
        names = [ref.name]
        if ref.type != TEXT_CONCEPT_TYPE:
            names += sorted(m for m in mentions.get(ref.key, ()) if is_synonym(m, ref.name, filler))
        forms = tuple(dict.fromkeys(f for name in names for f in name_forms(name)))
        words = tuple(w for w in (content_words(f, filler) for f in forms) if w)
        named[ref.key] = _Named(ref, forms, words)

    clusters: dict[str, _Cluster] = {}
    owner: dict[str, str] = {}
    for key, ref in by_key.items():
        entities = [key] if ref.type != TEXT_CONCEPT_TYPE else []
        clusters[key] = _Cluster([key], entities)
        owner[key] = key

    separated = {frozenset(pair) for pair in overrides.separations}
    mergeable = [
        k
        for k, n in named.items()
        if n.ref.type not in NEVER_MERGED_TYPES and not is_compound(n.ref.name) and n.words
    ]

    candidates: list[tuple[float, str, str]] = []
    by_words: dict[frozenset[str], list[str]] = defaultdict(list)
    for key in mergeable:
        for words in set(named[key].words):
            by_words[words].append(key)
    same_pairs = {
        tuple(sorted(pair)) for keys in by_words.values() for pair in combinations(keys, 2)
    }
    candidates.extend((2.0, a, b) for a, b in same_pairs)

    by_initial: dict[str, list[str]] = defaultdict(list)
    for key in mergeable:
        for initial in {f[0].lower() for f in named[key].forms if f}:
            by_initial[initial].append(key)
    abbreviation_pairs: set[tuple[str, str]] = set()
    for keys in by_initial.values():
        for a, b in combinations(sorted(set(keys)), 2):
            if (a, b) not in same_pairs and _abbreviates(named[a], named[b]):
                abbreviation_pairs.add((a, b))
    if abbreviation_pairs:
        names = sorted({by_key[k].name for pair in abbreviation_pairs for k in pair})
        vectors = embed(names)
        for a, b in abbreviation_pairs:
            similarity = float(np.dot(vectors[by_key[a].name], vectors[by_key[b].name]))
            if similarity >= config.abbreviation_threshold:
                candidates.append((similarity, a, b))

    def entity_kind(key: str) -> bool:
        return by_key[key].type != TEXT_CONCEPT_TYPE

    for _, a, b in sorted(candidates, key=lambda c: (-c[0], c[1], c[2])):
        if entity_kind(a) and entity_kind(b):
            continue
        first, second = clusters[owner[a]], clusters[owner[b]]
        if first is second or (first.entities and second.entities):
            continue
        across = [(x, y) for x in first.keys for y in second.keys]
        if any(frozenset(p) in separated for p in across):
            continue
        if any(_relation(named[x], named[y]) == "clash" for x, y in across):
            continue
        _join(clusters, owner, owner[a], owner[b])

    # Overrides join whole groups: a member brings every concept merged with it, so a listed
    # spelling carries its variants along.
    forced: set[str] = set()
    fixed: dict[str, str] = {}
    for merge in overrides.merges:
        missing = [k for k in (merge.canonical, *merge.members) if k not in by_key]
        if missing:
            logger.info("override merge into %s: not in the data: %s", merge.canonical, missing)
        if merge.canonical not in by_key:
            continue
        for member in merge.members:
            if member not in by_key or owner[member] == owner[merge.canonical]:
                continue
            target, joining = clusters[owner[merge.canonical]], clusters[owner[member]]
            meets = [
                (x, y) for x in target.keys for y in joining.keys if frozenset((x, y)) in separated
            ]
            if meets:
                raise ValueError(
                    f"override merge into {merge.canonical} joins separated concepts {meets[0]}"
                )
            forced.update(joining.keys)
            _join(clusters, owner, owner[merge.canonical], owner[member])
        fixed[owner[merge.canonical]] = merge.canonical

    canonical: dict[str, str] = {}
    merges: list[Merge] = []
    for cluster_id, cluster in clusters.items():
        if cluster_id in fixed:
            chosen = fixed[cluster_id]
        elif cluster.entities:
            chosen = min(cluster.entities)
        else:
            chosen = min(cluster.keys, key=lambda k: (-usage.get(k, 0), len(by_key[k].name), k))
        for key in cluster.keys:
            canonical[key] = chosen
        if len(cluster.keys) == 1:
            continue
        pulled = sorted(set(cluster.keys) & forced - {chosen})
        if pulled:
            merges.append(Merge(canonical=chosen, members=[chosen, *pulled], source="override"))
        automatic = sorted(set(cluster.keys) - forced - {chosen})
        if automatic:
            merges.append(Merge(canonical=chosen, members=[chosen, *automatic], source="auto"))
    return ConceptMap(canonical=canonical, merges=merges, added=added)


class NameEncoder(Protocol):
    def encode_queries(self, queries: Sequence[str]) -> np.ndarray: ...


class EmbeddingCache:
    """Unit-length name embeddings, kept on disk so that a rebuild encodes only new names. A
    cache made with another model is ignored."""

    def __init__(self, path: Path, model: str, encoder: Callable[[], NameEncoder]) -> None:
        self._path = path
        self._model = model
        self._encoder = encoder
        self._vectors: dict[str, np.ndarray] | None = None

    def _load(self) -> dict[str, np.ndarray]:
        if self._vectors is None:
            self._vectors = {}
            if self._path.exists():
                with np.load(self._path, allow_pickle=False) as data:
                    if str(data["model"]) == self._model:
                        self._vectors = dict(
                            zip(data["names"].tolist(), data["vectors"], strict=True)
                        )
        return self._vectors

    def __call__(self, names: Sequence[str]) -> dict[str, np.ndarray]:
        vectors = self._load()
        missing = sorted(set(names) - vectors.keys())
        if missing:
            encoded = self._encoder().encode_queries(missing)
            encoded = encoded / np.linalg.norm(encoded, axis=1, keepdims=True)
            vectors.update(zip(missing, encoded, strict=True))
            self._save(vectors)
        return {name: vectors[name] for name in names}

    def _save(self, vectors: Mapping[str, np.ndarray]) -> None:
        names = sorted(vectors)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        partial = self._path.with_name(self._path.name + ".partial")
        with partial.open("wb") as f:
            np.savez(
                f,
                model=np.array(self._model),
                names=np.array(names),
                vectors=np.stack([vectors[n] for n in names]).astype(np.float32),
            )
        partial.replace(self._path)
