# Module 5: UI, Integration & Evaluation

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

No paper at hand? `python -m evaluation.make_sample_pdf papers/sample_paper.pdf` creates a small two-column one.

## How the modules plug in

The UI only talks to `Pipeline` (`rag_app/pipeline.py`). Each stage is an object with one or two methods, and the data passed between stages is defined in `rag_app/schemas.py`:

| Module | Class has to provide | Returns |
|---|---|---|
| 1 Parsing & Chunking | `parse(pdf_path)` | `list[Chunk]` (text, source, page, section) |
| 2 Vector DB & Retrieval | `index(chunks)`, `search(query, k)` | `list[RetrievedChunk]` (chunk + score) |
| 4 Synthesis Agent | `synthesize(question, retrieved)` | `Answer` (text with `[1]`, `[2]` citations + cited chunk ids) |
| 3 Fact-Check Agent | `check(answer, retrieved)` | `Verification` (verdict, score, per-sentence checks) |

Until a real module is merged, a simple stand-in from `rag_app/baseline.py` runs in its place (PyMuPDF, BM25, extractive answer, word-overlap check; no LLM). To connect your module, swap its line in `build_pipeline()` at the bottom of `pipeline.py`. If your function names differ, wrap them in a small class there. Give the class a `name` attribute and the UI shows it under "Etkin modüller".

## Evaluate

```bash
python -m evaluation.run_eval evaluation/questions.example.json --pdf-dir papers/
pytest
```

Put test PDFs in `papers/` (git-ignored) and add questions in the format of `evaluation/questions.example.json`. The script reports retrieval hit@k, keyword recall, groundedness, abstention on unanswerable questions and latency, and writes per-question rows to `evaluation/results.csv`.
