"""Runs a question set through the pipeline and reports how it did.

Usage:
    python -m evaluation.run_eval evaluation/questions.example.json --pdf-dir papers/

Each question in the JSON file has:
    pdf                 file name inside --pdf-dir
    question            the question to ask
    expected_page       (optional) page the answer is on
    expected_keywords   (optional) strings a correct answer must contain
    answerable          (optional) false for questions the paper cannot answer

Metrics:
    retrieval hit@k     expected_page is among the retrieved chunks
    keyword recall      share of expected_keywords found in the answer
    grounded            share of answer sentences the fact-checker supports
    abstained           unanswerable questions that were not answered as "supported"
"""

from __future__ import annotations

import argparse
import csv
import json
import os

from rag_app import build_pipeline


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def evaluate(questions: list[dict], pdf_dir: str, k: int = 5) -> tuple[list[dict], dict]:
    pipelines = {}
    rows = []
    for item in questions:
        pdf = item["pdf"]
        if pdf not in pipelines:  # one index per paper, so papers don't leak into each other
            pipelines[pdf] = build_pipeline()
            pipelines[pdf].add_pdf(os.path.join(pdf_dir, pdf))
        result = pipelines[pdf].ask(item["question"], k=k)

        answerable = item.get("answerable", True)
        row = {
            "pdf": pdf,
            "question": item["question"],
            "answerable": answerable,
            "retrieval_hit": None,
            "keyword_recall": None,
            "grounded": result.verification.score,
            "verdict": result.verification.verdict,
            "abstained": None,
            "seconds": round(result.seconds, 4),
            "answer": result.answer.text,
        }
        if not answerable:
            row["abstained"] = result.verification.verdict != "supported"
        else:
            if "expected_page" in item:
                row["retrieval_hit"] = item["expected_page"] in {r.chunk.page for r in result.retrieved}
            keywords = item.get("expected_keywords", [])
            if keywords:
                answer = result.answer.text.lower()
                row["keyword_recall"] = sum(kw.lower() in answer for kw in keywords) / len(keywords)
        rows.append(row)

    answerable_rows = [r for r in rows if r["answerable"]]
    summary = {
        "questions": len(rows),
        "retrieval_hit_at_k": _mean([float(r["retrieval_hit"]) for r in rows if r["retrieval_hit"] is not None]),
        "keyword_recall": _mean([r["keyword_recall"] for r in rows if r["keyword_recall"] is not None]),
        "grounded": _mean([r["grounded"] for r in answerable_rows]),
        "abstained": _mean([float(r["abstained"]) for r in rows if r["abstained"] is not None]),
        "avg_seconds": _mean([r["seconds"] for r in rows]),
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("questions", help="JSON file with the question set")
    parser.add_argument("--pdf-dir", default=".", help="folder that holds the PDFs")
    parser.add_argument("-k", type=int, default=5, help="chunks to retrieve per question")
    parser.add_argument("--out", default="evaluation/results.csv", help="where to write per-question results")
    args = parser.parse_args()

    with open(args.questions, encoding="utf-8") as handle:
        questions = json.load(handle)
    rows, summary = evaluate(questions, args.pdf_dir, k=args.k)

    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        hit = {True: "hit ", False: "MISS", None: " -  "}[row["retrieval_hit"]]
        print(f"[{hit}] {row['verdict']:<11} {row['question']}")
    print()
    for name, value in summary.items():
        shown = "-" if value is None else f"{value:.3f}" if isinstance(value, float) else value
        print(f"{name:<20} {shown}")
    print(f"\nper-question results: {args.out}")


if __name__ == "__main__":
    main()
