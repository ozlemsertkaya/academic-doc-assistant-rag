"""The single flow that joins the modules: parse -> index -> retrieve ->
synthesize -> fact-check.

INTEGRATION POINT: `build_pipeline()` is the only place that decides which
implementation runs for each stage. When a teammate's module is merged, import
it here (wrapped in a small adapter if its function names differ from
`schemas.py`) and swap it for the baseline.
"""

from __future__ import annotations

import time

from . import baseline
from .schemas import (
    Chunk,
    FactChecker,
    Parser,
    PipelineResult,
    Retriever,
    StageTrace,
    Synthesizer,
)


def _name(component) -> str:
    return getattr(component, "name", type(component).__name__)


class Pipeline:
    def __init__(self, parser: Parser, retriever: Retriever, synthesizer: Synthesizer, fact_checker: FactChecker):
        self.parser = parser
        self.retriever = retriever
        self.synthesizer = synthesizer
        self.fact_checker = fact_checker
        self.chunks: list[Chunk] = []

    @property
    def stages(self) -> dict[str, str]:
        """Which implementation is bound to each stage (shown in the UI)."""
        return {
            "1 · Parsing & Chunking": _name(self.parser),
            "2 · Vector DB & Retrieval": _name(self.retriever),
            "3 · Fact-Check Agent": _name(self.fact_checker),
            "4 · Synthesis Agent": _name(self.synthesizer),
        }

    @property
    def sources(self) -> list[str]:
        return list(dict.fromkeys(chunk.source for chunk in self.chunks))

    def add_pdf(self, pdf_path: str) -> list[Chunk]:
        """Parse one PDF and add its chunks to the index."""
        new_chunks = self.parser.parse(pdf_path)
        self.chunks.extend(new_chunks)
        self.retriever.index(self.chunks)
        return new_chunks

    def remove_source(self, source: str) -> None:
        self.chunks = [chunk for chunk in self.chunks if chunk.source != source]
        self.retriever.index(self.chunks)

    def ask(self, question: str, k: int = 5) -> PipelineResult:
        trace: list[StageTrace] = []

        start = time.perf_counter()
        retrieved = self.retriever.search(question, k=k)
        pages = ", ".join(f"s.{item.chunk.page}" for item in retrieved) or "sonuç yok"
        trace.append(StageTrace("Arama", _name(self.retriever), time.perf_counter() - start, f"{len(retrieved)} parça: {pages}"))

        start = time.perf_counter()
        answer = self.synthesizer.synthesize(question, retrieved)
        trace.append(StageTrace("Sentez", _name(self.synthesizer), time.perf_counter() - start, f"{len(answer.citations)} kaynak atfı"))

        start = time.perf_counter()
        verification = self.fact_checker.check(answer, retrieved)
        supported = sum(claim.supported for claim in verification.claims)
        trace.append(
            StageTrace("Doğrulama", _name(self.fact_checker), time.perf_counter() - start, f"{supported}/{len(verification.claims)} cümle destekleniyor")
        )

        return PipelineResult(question=question, retrieved=retrieved, answer=answer, verification=verification, trace=trace)


def build_pipeline() -> Pipeline:
    return Pipeline(
        parser=baseline.BaselineParser(),  # TODO(module 1): real parser
        retriever=baseline.BaselineRetriever(),  # TODO(module 2): vector store retriever
        synthesizer=baseline.BaselineSynthesizer(),  # TODO(module 4): synthesis agent
        fact_checker=baseline.BaselineFactChecker(),  # TODO(module 3): fact-check agent
    )
