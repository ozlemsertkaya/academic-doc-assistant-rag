"""Stand-in implementations of modules 1-4.

These exist so the UI and the evaluation can run end to end before the real
modules are merged. They use no LLM and no embedding model: parsing is plain
PyMuPDF, retrieval is BM25, the answer is extractive and the fact check is
word overlap. Each one is replaced in `pipeline.py` when its real module lands.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter

from .schemas import Answer, Chunk, ClaimCheck, RetrievedChunk, Verification

_WORD = re.compile(r"[0-9A-Za-zÇĞİÖŞÜçğıöşü]+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9])")
_STOPWORDS = frozenset(
    """a an and are as at be by for from has have in is it its of on or that the
    this to was were which with what how why when who does do
    ve veya ile bir bu şu için de da mi mı mu mü ne nasıl neden hangi kim nedir
    olarak olan gibi daha en çok""".split()
)


def tokenize(text: str) -> list[str]:
    words = (w.lower() for w in _WORD.findall(text))
    return [w for w in words if w not in _STOPWORDS and len(w) > 1]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


class BaselineParser:
    """Reads a PDF block by block in reading order and packs blocks into chunks."""

    name = "baseline: PyMuPDF blocks"

    def __init__(self, max_chars: int = 900, min_chars: int = 80):
        self.max_chars = max_chars
        self.min_chars = min_chars

    def parse(self, pdf_path: str) -> list[Chunk]:
        import pymupdf

        source = os.path.basename(pdf_path)
        chunks: list[Chunk] = []
        section = ""
        with pymupdf.open(pdf_path) as doc:
            for page_no, page in enumerate(doc, start=1):
                buffer = ""
                # sort=True orders blocks top-left to bottom-right, which is
                # wrong for two-column pages, so order by column first.
                for text in self._blocks_in_reading_order(page):
                    if self._looks_like_heading(text):
                        # A chunk never runs across a section boundary.
                        self._emit(chunks, buffer, source, page_no, section)
                        buffer = ""
                        section = text
                        continue
                    if buffer and len(buffer) + len(text) > self.max_chars:
                        self._emit(chunks, buffer, source, page_no, section)
                        buffer = ""
                    buffer = f"{buffer} {text}".strip()
                self._emit(chunks, buffer, source, page_no, section)
        return chunks

    @staticmethod
    def _blocks_in_reading_order(page) -> list[str]:
        middle = page.rect.width / 2
        blocks = []
        for x0, y0, x1, _y1, text, _no, block_type in page.get_text("blocks"):
            text = " ".join(text.split())
            if block_type != 0 or not text:
                continue
            spans_page = x0 < middle - 20 and x1 > middle + 20
            column = 0 if spans_page or x0 < middle else 1
            blocks.append((spans_page, column, y0, text))
        if not any(not spans and column == 1 for spans, column, _, _ in blocks):
            return [text for *_, text in sorted(blocks, key=lambda b: b[2])]

        # Two columns: full-width blocks (title, wide tables) split the page
        # into bands; inside a band read the left column, then the right.
        ordered: list[str] = []
        band: list[tuple] = []
        for block in sorted(blocks, key=lambda b: b[2]):
            if block[0]:
                ordered += [b[3] for b in sorted(band, key=lambda b: (b[1], b[2]))]
                ordered.append(block[3])
                band = []
            else:
                band.append(block)
        ordered += [b[3] for b in sorted(band, key=lambda b: (b[1], b[2]))]
        return ordered

    @staticmethod
    def _looks_like_heading(text: str) -> bool:
        if len(text) > 70 or text.endswith((".", ",", ";", ":")):
            return False
        return bool(re.match(r"^(\d+(\.\d+)*\.?\s+)?[A-ZÇĞİÖŞÜ]", text)) and len(text.split()) <= 8

    def _emit(self, chunks: list[Chunk], text: str, source: str, page: int, section: str) -> None:
        if len(text) < self.min_chars:
            return
        chunks.append(
            Chunk(id=f"{source}#p{page}c{len(chunks)}", text=text, source=source, page=page, section=section)
        )


class BaselineRetriever:
    """BM25 keyword search over the chunks."""

    name = "baseline: BM25"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        self._term_counts: list[Counter] = []
        self._doc_freq: Counter = Counter()
        self._avg_len = 0.0

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        self._term_counts = [Counter(tokenize(c.text)) for c in self.chunks]
        self._doc_freq = Counter(term for counts in self._term_counts for term in counts)
        total = sum(sum(counts.values()) for counts in self._term_counts)
        self._avg_len = total / len(self.chunks) if self.chunks else 0.0

    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        terms = tokenize(query)
        n = len(self.chunks)
        scored = []
        for chunk, counts in zip(self.chunks, self._term_counts):
            length = sum(counts.values())
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                df = self._doc_freq[term]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                norm = tf + self.k1 * (1 - self.b + self.b * length / self._avg_len)
                score += idf * tf * (self.k1 + 1) / norm
            if score > 0:
                scored.append(RetrievedChunk(chunk=chunk, score=score))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]


class BaselineSynthesizer:
    """Extractive answer: the sentences that share the most words with the question."""

    name = "baseline: extractive"

    def __init__(self, max_sentences: int = 3):
        self.max_sentences = max_sentences

    def synthesize(self, question: str, retrieved: list[RetrievedChunk]) -> Answer:
        query_terms = set(tokenize(question))
        candidates = []
        for position, item in enumerate(retrieved, start=1):
            for sentence in split_sentences(item.chunk.text):
                overlap = len(query_terms & set(tokenize(sentence)))
                if overlap and 30 <= len(sentence) <= 400:
                    candidates.append((overlap, -position, sentence, position, item.chunk.id))
        if not candidates:
            return Answer(text="Bu soruya yüklenen belgelerde bir yanıt bulunamadı.")

        candidates.sort(reverse=True)
        picked = sorted(candidates[: self.max_sentences], key=lambda c: c[3])
        text = " ".join(f"{sentence} [{position}]" for _, _, sentence, position, _ in picked)
        citations = list(dict.fromkeys(chunk_id for *_, chunk_id in picked))
        return Answer(text=text, citations=citations)


class BaselineFactChecker:
    """Marks a sentence as supported when most of its words appear in one chunk."""

    name = "baseline: word overlap"

    def __init__(self, threshold: float = 0.6):
        self.threshold = threshold

    def check(self, answer: Answer, retrieved: list[RetrievedChunk]) -> Verification:
        chunk_terms = [(item.chunk.id, set(tokenize(item.chunk.text))) for item in retrieved]
        claims = []
        for sentence in split_sentences(re.sub(r"\[\d+\]", "", answer.text)):
            terms = set(tokenize(sentence))
            if not terms:
                continue
            best_id, best = None, 0.0
            for chunk_id, words in chunk_terms:
                share = len(terms & words) / len(terms)
                if share > best:
                    best_id, best = chunk_id, share
            supported = best >= self.threshold
            claims.append(
                ClaimCheck(claim=sentence, supported=supported, evidence_chunk_id=best_id if supported else None, score=best)
            )

        if not claims or not answer.citations:
            return Verification(verdict="unsupported", score=0.0, claims=claims)
        score = sum(c.supported for c in claims) / len(claims)
        verdict = "supported" if score == 1 else "partial" if score > 0 else "unsupported"
        return Verification(verdict=verdict, score=score, claims=claims)
