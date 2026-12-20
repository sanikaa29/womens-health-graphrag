import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from backend.retrieval.records import Chunk, Sentence
from ingestion.pubmed_parser import Paper
from ingestion.sentences import AbstractPart, abstract_parts

MAX_TOKENS = 512
WHOLE_ABSTRACT = "abstract"

type TokenCounter = Callable[[str, str], int]


class ChunkTooLongError(ValueError):
    pass


def load_token_counter(model_name: str) -> TokenCounter:
    """Counts tokens of a (title, text) pair as the article encoder sees it, special tokens
    included. Uses only locally cached tokenizer files."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)

    def count(title: str, text: str) -> int:
        return len(tokenizer(title, text)["input_ids"])

    return count


def section_slug(label: str | None) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (label or "").lower()).strip("_")
    return slug or WHOLE_ABSTRACT


@dataclass
class _Piece:
    sections: list[str]
    text: str
    first_sentence: int
    last_sentence: int
    mergeable: bool


def _labelled(label: str | None, body: str) -> str:
    return f"{label}: {body}" if label else body


class _Chunker:
    def __init__(
        self, paper: Paper, sentences: Sequence[Sentence], count: TokenCounter, max_tokens: int
    ) -> None:
        self.paper = paper
        self.sentences = sentences
        self.count = count
        self.max_tokens = max_tokens

    def fits(self, text: str) -> bool:
        return self.count(self.paper.title, text) <= self.max_tokens

    def chunk(self) -> list[Chunk]:
        abstract = self.paper.abstract
        if not self.sentences or self.fits(abstract):
            last = len(self.sentences) - 1
            return self._build([_Piece([WHOLE_ABSTRACT], abstract, 0, max(last, 0), False)])

        parts = abstract_parts(self.paper)
        pieces: list[_Piece] = []
        for part in parts:
            pieces.extend(self._part_pieces(part, merge=len(parts) > 1))
        return self._build(self._merge(pieces))

    def _part_sentences(self, part: AbstractPart) -> list[Sentence]:
        return [s for s in self.sentences if part.start <= s.start_char < part.end]

    def _part_pieces(self, part: AbstractPart, *, merge: bool) -> list[_Piece]:
        sentences = self._part_sentences(part)
        if not sentences:
            return []
        slug = section_slug(part.label)
        body = self.paper.abstract[part.start : part.end]
        text = _labelled(part.label, body)
        if merge and self.fits(text):
            return [_Piece([slug], text, sentences[0].position, sentences[-1].position, True)]
        return self._pack_sentences(part.label, slug, sentences)

    def _pack_sentences(
        self, label: str | None, slug: str, sentences: Sequence[Sentence]
    ) -> list[_Piece]:
        abstract = self.paper.abstract
        pieces: list[_Piece] = []
        group: list[Sentence] = []

        def span(items: Sequence[Sentence]) -> str:
            return _labelled(label, abstract[items[0].start_char : items[-1].end_char])

        for sentence in sentences:
            if group and self.fits(span([*group, sentence])):
                group.append(sentence)
                continue
            if group:
                pieces.append(
                    _Piece([slug], span(group), group[0].position, group[-1].position, False)
                )
                group = []
            if self.fits(span([sentence])):
                group = [sentence]
            else:
                pieces.extend(self._split_sentence(label, slug, sentence))
        if group:
            pieces.append(_Piece([slug], span(group), group[0].position, group[-1].position, False))
        return pieces

    def _split_sentence(self, label: str | None, slug: str, sentence: Sentence) -> list[_Piece]:
        pieces: list[_Piece] = []
        words: list[str] = []
        for word in sentence.text.split():
            candidate = _labelled(label, " ".join([*words, word]))
            if words and not self.fits(candidate):
                pieces.append(self._word_piece(label, slug, sentence, words))
                words = []
            words.append(word)
        if words:
            pieces.append(self._word_piece(label, slug, sentence, words))
        return pieces

    def _word_piece(
        self, label: str | None, slug: str, sentence: Sentence, words: list[str]
    ) -> _Piece:
        text = _labelled(label, " ".join(words))
        if not self.fits(text):
            raise ChunkTooLongError(
                f"PMID {self.paper.pmid}: a single word does not fit in {self.max_tokens} tokens"
            )
        return _Piece([slug], text, sentence.position, sentence.position, False)

    def _merge(self, pieces: list[_Piece]) -> list[_Piece]:
        merged: list[_Piece] = []
        for piece in pieces:
            previous = merged[-1] if merged else None
            if previous and previous.mergeable and piece.mergeable:
                text = f"{previous.text}\n{piece.text}"
                if self.fits(text):
                    previous.sections.extend(piece.sections)
                    previous.text = text
                    previous.last_sentence = piece.last_sentence
                    continue
            merged.append(piece)
        return merged

    def _build(self, pieces: list[_Piece]) -> list[Chunk]:
        chunks = []
        for position, piece in enumerate(pieces):
            token_count = self.count(self.paper.title, piece.text)
            if token_count > self.max_tokens:
                raise ChunkTooLongError(
                    f"PMID {self.paper.pmid}: chunk {position} has {token_count} tokens"
                )
            section = "+".join(dict.fromkeys(piece.sections))
            chunks.append(
                Chunk(
                    chunk_id=f"{self.paper.pmid}:{section}:{position}",
                    pmid=self.paper.pmid,
                    section=section,
                    position=position,
                    title=self.paper.title,
                    text=piece.text,
                    token_count=token_count,
                    first_sentence=piece.first_sentence,
                    last_sentence=piece.last_sentence,
                )
            )
        return chunks


def chunk_paper(
    paper: Paper,
    sentences: Sequence[Sentence],
    count: TokenCounter,
    max_tokens: int = MAX_TOKENS,
) -> list[Chunk]:
    """Splits a paper's abstract into chunks of at most max_tokens, each paired with the title.

    An abstract that fits becomes one chunk. Otherwise adjacent structured sections are merged
    while they fit, an oversized section is packed sentence by sentence, and a sentence that
    alone is too long is split between words.
    """
    return _Chunker(paper, sentences, count, max_tokens).chunk()
