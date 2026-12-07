from ragqa.evaluate import DEFAULT_VARIANT, run
from tests.conftest import DOCS, EVAL


def test_quality_gate_on_the_bundled_eval_set():
    """Regression guard: if a change makes retrieval worse, this test fails."""
    report = run(DOCS, EVAL, min_score=0.10)
    default = report["variants"][DEFAULT_VARIANT]

    assert default["hit@3"] >= 0.95
    assert default["hit@1"] >= 0.85
    assert default["abstain_wrong"].startswith("0/")  # never refuses an answerable question
    assert default["abstain_auc"] >= 0.95
