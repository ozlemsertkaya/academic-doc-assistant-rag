import json
import os

import pytest

from evaluation.make_sample_pdf import make_sample_pdf
from evaluation.run_eval import evaluate
from rag_app import build_pipeline

ROOT = os.path.dirname(os.path.dirname(__file__))


@pytest.fixture(scope="module")
def pdf_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("papers")
    make_sample_pdf(str(folder / "sample_paper.pdf"))
    return str(folder)


@pytest.fixture(scope="module")
def pipeline(pdf_dir):
    pipeline = build_pipeline()
    pipeline.add_pdf(os.path.join(pdf_dir, "sample_paper.pdf"))
    return pipeline


def test_two_column_page_is_read_column_by_column(pipeline):
    text = " ".join(chunk.text for chunk in pipeline.chunks if chunk.page == 1)
    # Left column (Introduction, Dataset) must come before the right one (Method).
    assert text.index("SciQA-500 dataset") < text.index("dense encoder")
    # A line of the left column must not be glued to a line of the right column.
    assert "manual search slow" in text


def test_chunks_carry_page_and_section(pipeline):
    limitations = [c for c in pipeline.chunks if "latency" in c.text]
    assert limitations and limitations[0].page == 2
    assert "Limitations" in limitations[0].section


def test_answer_is_cited_and_verified(pipeline):
    result = pipeline.ask("What accuracy does AGR reach?")
    assert "81.4" in result.answer.text
    assert result.answer.citations
    assert result.verification.verdict == "supported"
    assert [stage.name for stage in result.trace] == ["Arama", "Sentez", "Doğrulama"]


def test_question_outside_the_paper_is_not_marked_supported(pipeline):
    result = pipeline.ask("What is the capital of France?")
    assert result.verification.verdict != "supported"


def test_remove_source_empties_the_index(pdf_dir):
    pipeline = build_pipeline()
    pipeline.add_pdf(os.path.join(pdf_dir, "sample_paper.pdf"))
    pipeline.remove_source("sample_paper.pdf")
    assert pipeline.chunks == []
    assert pipeline.ask("dataset").retrieved == []


def test_example_question_set_passes(pdf_dir):
    with open(os.path.join(ROOT, "evaluation", "questions.example.json"), encoding="utf-8") as handle:
        questions = json.load(handle)
    rows, summary = evaluate(questions, pdf_dir)
    assert len(rows) == len(questions)
    assert summary["retrieval_hit_at_k"] == 1.0
    assert summary["abstained"] == 1.0
