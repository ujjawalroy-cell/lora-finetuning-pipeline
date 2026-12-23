"""Scoring, breakdowns and the head-to-head statistics."""

import pytest
from sklearn.metrics import f1_score

from lora_pipeline.evaluation.metrics import (
    bootstrap_ci,
    classification_metrics,
    group_accuracy,
    head_to_head,
    mcnemar_exact,
    paired_bootstrap_diff,
)
from lora_pipeline.evaluation.scoring import score
from lora_pipeline.task import INVALID

LABELS = ["A", "B", "C"]


def test_classification_metrics_basic():
    gold = ["A", "A", "B", "C"]
    pred = ["A", "B", "B", INVALID]
    m = classification_metrics(gold, pred, LABELS, strict=[True, True, False, False], valid=[True, True, True, False])
    assert m["accuracy"] == 0.5
    assert m["strict_accuracy"] == 0.25  # only the first is both strict and correct
    assert m["valid_rate"] == 0.75
    assert m["macro_f1"] == pytest.approx(f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0), abs=1e-4)
    assert m["per_label"]["C"]["recall"] == 0.0
    assert {"gold": "A", "pred": "B", "count": 1} in m["top_confusions"]


def test_group_accuracy():
    out = group_accuracy(["A", "B", "C"], ["A", "C", "C"], ["x", "x", "y"])
    assert out == {"x": {"n": 2, "accuracy": 0.5}, "y": {"n": 1, "accuracy": 1.0}}


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 * 0.5**10)
    assert mcnemar_exact(5, 5) == pytest.approx(1.0)


def test_bootstrap_ci_contains_point_estimate():
    correct = [True] * 70 + [False] * 30
    lo, hi = bootstrap_ci(correct, n_boot=500, seed=0)
    assert lo < 0.7 < hi
    assert hi - lo < 0.25


def test_paired_bootstrap_diff_sign():
    a = [False] * 50 + [True] * 50
    b = [True] * 100
    d = paired_bootstrap_diff(a, b, n_boot=500, seed=0)
    assert d["diff"] == 0.5 and d["ci_low"] > 0


def _rows(correct):
    return [{"id": str(i), "correct": c, "label": "A", "pred": "A" if c else "B", "raw": "", "input": "t"}
            for i, c in enumerate(correct)]


def test_head_to_head_counts():
    a = _rows([True, True, False, False])
    b = _rows([True, False, True, True])
    h = head_to_head(a, b, n_boot=200)
    assert (h["both_correct"], h["b_broke_a"], h["b_fixed_a"], h["both_wrong"]) == (1, 1, 2, 0)
    assert [x["id"] for x in h["helped"]] == ["2", "3"]
    assert [x["id"] for x in h["hurt"]] == ["1"]


def test_score_adds_breakdowns(taxonomy):
    rows = [
        {"id": "1", "input": "x", "label": "Notices", "family": "general_provisions", "challenge_type": "short"},
        {"id": "2", "input": "y", "label": "Authority", "family": "representations_and_warranties", "challenge_type": "short"},
    ]
    preds, m = score(rows, ["Notices", "The answer is Authorizations"], taxonomy)
    assert [p["correct"] for p in preds] == [True, False]
    assert preds[1]["pred"] == "Authorizations" and not preds[1]["strict"]
    assert m["by_family"]["general_provisions"]["accuracy"] == 1.0
    assert m["by_challenge_type"]["short"]["n"] == 2
