"""Creates a small two-column "paper" so the app and the evaluation can be
tried without downloading anything.

Usage:  python -m evaluation.make_sample_pdf [output.pdf]
"""

from __future__ import annotations

import sys

import pymupdf

TITLE = "Attention-Guided Retrieval for Academic Question Answering"

LEFT = [
    ("1 Introduction",
     "Academic papers are long and densely written, which makes manual search slow. "
     "This paper proposes AGR, an attention-guided retrieval method that ranks passages "
     "by their relevance to a question. The main contribution is a reranking step that "
     "reduces hallucinated answers in retrieval-augmented generation."),
    ("2 Dataset",
     "We evaluate on the SciQA-500 dataset, which contains 500 questions written by "
     "graduate students over 120 computer science papers. Each question is paired with "
     "the page where its answer appears."),
]
RIGHT = [
    ("3 Method",
     "AGR first retrieves twenty candidate passages with a dense encoder. A cross-attention "
     "reranker then scores each candidate against the question and keeps the top five. "
     "The generator is instructed to cite the passage number after every sentence."),
    ("4 Results",
     "AGR reaches 81.4 percent answer accuracy on SciQA-500, compared with 72.9 percent for "
     "the dense retrieval baseline. The share of unsupported sentences drops from 18 percent "
     "to 6 percent."),
]
PAGE_2 = [
    ("5 Limitations",
     "The reranker adds 140 milliseconds of latency per question. The method was only tested "
     "on English papers, so its behaviour on Turkish documents is unknown. Tables and "
     "figures are ignored by the current parser."),
    ("6 Conclusion",
     "Reranking with cross-attention improves both accuracy and faithfulness. Future work "
     "will extend the approach to multilingual corpora and to table understanding."),
]


def _column(page, x0: float, x1: float, y: float, sections) -> None:
    for heading, body in sections:
        page.insert_textbox(pymupdf.Rect(x0, y, x1, y + 20), heading, fontsize=11, fontname="hebo")
        y += 22
        page.insert_textbox(pymupdf.Rect(x0, y, x1, y + 150), body, fontsize=9.5, fontname="helv")
        y += 160


def make_sample_pdf(path: str) -> str:
    doc = pymupdf.open()
    page = doc.new_page()  # A4: 595 x 842
    page.insert_textbox(pymupdf.Rect(60, 50, 535, 100), TITLE, fontsize=15, fontname="hebo", align=1)
    _column(page, 60, 285, 120, LEFT)
    _column(page, 310, 535, 120, RIGHT)
    page = doc.new_page()
    _column(page, 60, 285, 60, PAGE_2[:1])
    _column(page, 310, 535, 60, PAGE_2[1:])
    doc.save(path)
    doc.close()
    return path


if __name__ == "__main__":
    print(make_sample_pdf(sys.argv[1] if len(sys.argv) > 1 else "sample_paper.pdf"))
