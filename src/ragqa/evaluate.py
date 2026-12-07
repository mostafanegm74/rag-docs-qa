"""Measure retrieval quality on a labelled question set.

    python -m ragqa.evaluate

For every in-scope question the label says which phrase ("gold") must appear in the
retrieved passage. We report Hit@1, Hit@3 and MRR, plus how often the system correctly
abstains on out-of-scope questions. Several retriever variants are compared so that
design choices (hybrid vs single index, Arabic normalisation) are backed by numbers.
"""

import argparse
import json
from pathlib import Path

from sklearn.metrics import roc_auc_score

from ragqa import config
from ragqa.chunking import load_corpus
from ragqa.normalize import normalize
from ragqa.retriever import DenseRetriever, FusionRetriever, HybridRetriever

VARIANTS = {
    "word TF-IDF only": dict(word_weight=1.0),
    "char n-grams only": dict(word_weight=0.0),
    "hybrid, no Arabic normalisation": dict(word_weight=0.5, use_normalizer=False),
    "hybrid, no stopword removal": dict(word_weight=0.5, remove_stopwords=False),
    "hybrid + normalisation + stopwords (default)": dict(word_weight=0.5),
}
DEFAULT_VARIANT = "hybrid + normalisation + stopwords (default)"


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def _contains(chunk_text: str, gold: str) -> bool:
    return normalize(gold) in normalize(chunk_text)


def suggest_min_score(top1_in: list[float], top1_out: list[float]) -> float | None:
    """Midpoint between the best out-of-scope score and the worst in-scope score, if they are separable."""
    low, high = max(top1_out), min(top1_in)
    return round((low + high) / 2, 3) if high > low else None


def evaluate_variant(retriever, questions: list[dict], min_score: float) -> dict:
    in_scope = [q for q in questions if q["type"] != "out_of_scope"]
    out_scope = [q for q in questions if q["type"] == "out_of_scope"]

    ranks, failures, by_type = [], [], {}
    for q in in_scope:
        hits = retriever.search(q["question"], top_k=3)
        rank = next(
            (i for i, h in enumerate(hits, 1) if h.chunk.source == q["source"] and _contains(h.chunk.text, q["gold"])),
            None,
        )
        ranks.append(rank)
        by_type.setdefault(q["type"], []).append(rank)
        if rank is None:
            failures.append({"id": q["id"], "question": q["question"], "got": hits[0].chunk.source})

    def hit_at(rs, k):
        return round(sum(r is not None and r <= k for r in rs) / len(rs), 3)

    def mrr(rs):
        return round(sum(1 / r for r in rs if r) / len(rs), 3)

    top1_in = [retriever.search(q["question"], 1)[0].score for q in in_scope]
    top1_out = [retriever.search(q["question"], 1)[0].score for q in out_scope]
    abstained = sum(s < min_score for s in top1_out)
    false_abstain = sum(s < min_score for s in top1_in)
    # Threshold-free: how well does the top-1 score separate answerable from unanswerable questions?
    abstain_auc = roc_auc_score([1] * len(top1_in) + [0] * len(top1_out), top1_in + top1_out)

    return {
        "hit@1": hit_at(ranks, 1),
        "hit@3": hit_at(ranks, 3),
        "mrr": mrr(ranks),
        "by_type_hit@3": {t: hit_at(rs, 3) for t, rs in by_type.items()},
        "abstain_auc": round(float(abstain_auc), 3),
        "score_margin": round(min(top1_in) - max(top1_out), 3),
        "suggested_min_score": suggest_min_score(top1_in, top1_out),
        "abstain_correct": f"{abstained}/{len(out_scope)}",
        "abstain_wrong": f"{false_abstain}/{len(in_scope)}",
        "failures": failures,
    }


def dense_variants(chunks) -> dict:
    """Retrievers that use embeddings. Needs the optional `dense` extra and downloads the model once."""
    lexical = HybridRetriever(chunks)
    dense = DenseRetriever(chunks)
    return {
        "dense embeddings only": dense,
        "lexical + dense (50/50)": FusionRetriever(lexical, dense, 0.5),
    }


def run(docs_dir: Path, eval_path: Path, min_score: float, include_dense: bool = False) -> dict:
    chunks = load_corpus(docs_dir)
    questions = load_questions(eval_path)
    results = {
        name: evaluate_variant(HybridRetriever(chunks, **params), questions, min_score)
        for name, params in VARIANTS.items()
    }
    if include_dense:
        for name, retriever in dense_variants(chunks).items():
            results[name] = evaluate_variant(retriever, questions, min_score)
    return {
        "n_chunks": len(chunks),
        "n_questions": len(questions),
        "min_score": min_score,
        "variants": results,
    }


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def markdown_table(report: dict) -> str:
    rows = [
        "| Retriever | Hit@1 | Hit@3 | MRR | Abstain AUC | Score margin | Suggested min score |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in report["variants"].items():
        rows.append(
            f"| {name} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | {r['mrr']:.2f} "
            f"| {r['abstain_auc']:.2f} | {r['score_margin']:.3f} | {_fmt(r.get('suggested_min_score'))} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality on the labelled question set.")
    parser.add_argument(
        "--dense",
        action="store_true",
        help='also evaluate embedding retrievers (needs: pip install -e ".[dense]"; downloads a model once). '
        "Writes reports/eval_dense.json and leaves reports/eval.json untouched.",
    )
    args = parser.parse_args()

    try:
        report = run(config.docs_dir(), config.eval_path(), config.min_score(), include_dense=args.dense)
    except ImportError as exc:
        parser.exit(1, f"{exc}\n")
    out = config.reports_dir()
    out.mkdir(parents=True, exist_ok=True)
    name = "eval_dense.json" if args.dense else "eval.json"
    (out / name).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{report['n_questions']} questions, {report['n_chunks']} chunks, min_score={report['min_score']}\n")
    print(markdown_table(report))
    default = report["variants"][DEFAULT_VARIANT]
    print(f"\nDefault variant, Hit@3 by question type: {default['by_type_hit@3']}")
    print(
        f"At min_score={report['min_score']}: abstains on {default['abstain_correct']} out-of-scope, "
        f"wrongly abstains on {default['abstain_wrong']} in-scope"
    )
    if default["failures"]:
        print("\nFailures (default variant):")
        for f in default["failures"]:
            print(f"  #{f['id']} {f['question']!r} -> retrieved {f['got']}")


if __name__ == "__main__":
    main()
