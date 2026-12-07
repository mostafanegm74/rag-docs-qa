# RAG Docs Q&A (Arabic + English)

Ask questions in **Arabic or English** about a folder of documents and get an answer with its sources. Retrieval quality is **measured**, not guessed: the repo ships a labelled question set, an evaluation script and a regression test.

![Architecture](docs/architecture.png)

## What it does

- Splits markdown/text documents into section-sized chunks and indexes them with a **hybrid lexical retriever** (word TF-IDF + character n-gram TF-IDF).
- Normalises Arabic spelling variants (diacritics, alef forms, taa marbuta, Arabic-Indic digits) so *أجازة* and *الإجازة* match.
- **Abstains** ("I couldn't find this in the documents") when no passage scores above a threshold instead of inventing an answer.
- Answers with **Claude**, grounded only in the retrieved passages, when `ANTHROPIC_API_KEY` is set. Without a key it returns the best-matching passage, so everything runs offline for free.
- Serves everything through **FastAPI** (`POST /ask`) and a small **web page** at `/`, with tests, Docker and CI.
- Optional **embedding retrieval** (see below), off by default.

The sample corpus in `data/docs/` is a small fictional company handbook (leave, remote work, expenses, IT security, onboarding, reviews), written in both languages.

## Evaluation

`python -m ragqa.evaluate` runs 35 labelled questions: 24 direct, 7 paraphrased (including Egyptian dialect such as *ينفع أشتغل من البيت كام يوم؟*) and 4 out-of-scope. A retrieval counts as a hit only if the correct document **and** the answer-bearing passage are in the top-k.

| Retriever | Hit@1 | Hit@3 | MRR | Abstain AUC | Score margin | Suggested min score |
|---|---|---|---|---|---|---|
| word TF-IDF only | 0.84 | 0.94 | 0.89 | 1.00 | 0.116 | 0.058 |
| char n-grams only | 0.97 | 1.00 | 0.98 | 1.00 | 0.008 | 0.148 |
| hybrid, no Arabic normalisation | 0.87 | 1.00 | 0.94 | 1.00 | 0.048 | 0.099 |
| hybrid, no stopword removal | 0.97 | 1.00 | 0.98 | 0.98 | -0.052 | n/a |
| **hybrid + normalisation + stopwords (default)** | 0.90 | 1.00 | 0.95 | 1.00 | 0.049 | 0.096 |

*Abstain AUC* is how well the top-1 score separates answerable from unanswerable questions; *score margin* is the gap between the weakest answerable score and the strongest out-of-scope score; *suggested min score* is the midpoint of that gap (n/a when the two overlap).

What the numbers say:

- **Character n-grams carry the ranking.** They handle Arabic morphology and dialect spelling; word-only misses two paraphrases.
- **Stopword removal trades ranking for abstention.** Without it, "What is the capital of France?" scores 0.155 just by sharing "the/of/is", above some real questions (margin -0.052), so no threshold can work. With it, the default threshold of 0.10 abstains on all 4 out-of-scope questions and wrongly refuses none of the 31 answerable ones, at the cost of some Hit@1.
- **Arabic normalisation helps** (Hit@1 0.87 → 0.90).

**Honest limits.** The evaluation set is small and written by the same person who tuned the system, and the 0.10 threshold was chosen on it, so treat these as a regression harness rather than a benchmark. Pure lexical search cannot bridge real vocabulary gaps ("vacation" ↔ "leave") unless a few words happen to overlap.

## Quickstart

Requires Python 3.11+ (developed on 3.13).

```bash
git clone https://github.com/mostafanegm74/rag-docs-qa.git
cd rag-docs-qa
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m ragqa.evaluate        # reproduce the table above
uvicorn ragqa.api:app           # web page: http://127.0.0.1:8000  ·  API docs: /docs
```

Open `http://127.0.0.1:8000` for the web page (Arabic text renders right-to-left, sources expand to show the passage):

![Web page](docs/ui.png)

Or call the API:

```bash
curl -X POST http://127.0.0.1:8000/ask -H "content-type: application/json" \
  -d '{"question": "ينفع أشتغل من البيت كام يوم في الأسبوع؟", "top_k": 2}'
```

```json
{
  "answer": "يمكن للموظف العمل عن بُعد حتى يومين في الأسبوع. ...",
  "mode": "extractive",
  "sources": [{"source": "remote_work.ar", "heading": "الجدول الهجين", "score": 0.1805, "text": "..."}]
}
```

`mode` is `llm` (Claude answer), `extractive` (best passage) or `abstain` (nothing relevant found).

### Use your own documents

Put `.md` or `.txt` files in a folder (use `# Title` and `## Section` headings) and run `RAGQA_DOCS_DIR=path/to/folder uvicorn ragqa.api:app`. Write 20-30 questions for them in `data/eval/questions.jsonl` format and re-run the evaluation.

### Optional: embeddings (dense retrieval)

Lexical search cannot bridge vocabulary gaps ("vacation" vs "leave"). Embeddings can, because they compare meaning. The code for this is included but **off by default**, and the repo does **not** claim it is better: you measure it on your machine.

```bash
pip install -e ".[dense]"          # adds fastembed (ONNX, CPU only)
python -m ragqa.evaluate --dense   # downloads a ~0.2 GB multilingual model once; writes reports/eval_dense.json
```

The table gains two rows (`dense embeddings only`, `lexical + dense (50/50)`) with the same metrics, including a **suggested min score**. Embedding similarities sit on a different scale than TF-IDF, so the abstention threshold must be re-calibrated before use:

```bash
RAGQA_RETRIEVER=dense RAGQA_MIN_SCORE=<suggested value> uvicorn ragqa.api:app
```

The model is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` by default; change it with `RAGQA_EMBED_MODEL` (any model supported by fastembed). The unit tests for this code use a tiny stand-in encoder, so they check the wiring (fusion maths, factory, error messages), not the quality of a real model.

### Turn on Claude answers

```bash
pip install -e ".[llm]"
export ANTHROPIC_API_KEY=...       # never commit this; .env is git-ignored
uvicorn ragqa.api:app
```

The prompt (see `src/ragqa/generator.py`) tells the model to answer only from the numbered passages, reply in the question's language, cite passages like `[1]`, and treat passage text as data, not instructions. The model is configurable with `RAGQA_LLM_MODEL`.

## Docker

```bash
cp .env.example .env     # optionally add your ANTHROPIC_API_KEY
docker build -t rag-docs-qa .
docker run --rm -p 8000:8000 --env-file .env rag-docs-qa
```

The image uses the lexical retriever. Embeddings need the `dense` extra and a model download, so they are not baked in.

## Tests

```bash
pytest -q     # 42 tests: normalisation, chunking, retrieval, dense wiring, service, API, web page, quality gate
ruff check .
```

The Claude call is tested with a fake client (prompt content, parameters, response parsing). `tests/test_evaluate.py` fails if a change drops retrieval quality below the agreed floor.

## Project layout

```
src/ragqa/
  normalize.py   Arabic normalisation, stopwords
  chunking.py    markdown loader and section chunker
  retriever.py   hybrid TF-IDF retriever, optional dense retriever + fusion
  generator.py   Claude prompt + client (optional)
  service.py     retrieval, abstention, generation
  evaluate.py    labelled evaluation and variant comparison
  api.py         FastAPI app
  static/        single-page web UI (plain HTML + JS)
data/docs/       sample corpus (12 files, EN + AR)
data/eval/       labelled questions
```

## Next steps

- Measure the embedding retriever with `python -m ragqa.evaluate --dense` and keep it only if it helps on a larger, independently written question set; then try a reranker.
- Add an answer-faithfulness check (does each claim appear in the cited passage?).
- Larger, independently written evaluation set; tune the threshold on a dev split.

## License

MIT
