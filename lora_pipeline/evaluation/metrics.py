"""Scoring: classification metrics, breakdowns, and head-to-head statistics.

A single accuracy number hides most of what matters, so we report several views:

- accuracy           lenient parse; did the model pick the right category?
- strict_accuracy    did it also answer in the exact required format?
- valid_rate         how often could we map the output to *any* category?
- macro_f1           F1 averaged over categories, so small categories count as much
                     as large ones
- per-label / per-group breakdowns, and the most frequent confusions

For base-vs-fine-tuned comparisons we go further than "B has higher accuracy":

- bootstrap confidence intervals: resample the test set with replacement 2,000 times
  to see how much the accuracy would wobble on a different sample of clauses;
- McNemar's exact test: both models answered the *same* examples, so the right
  question is whether "B right, A wrong" happens more often than "A right, B wrong"
  by more than chance. Only the disagreements carry information;
- helped / hurt lists: every example the fine-tune fixed, and every regression.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score, precision_recall_fscore_support


def classification_metrics(
    gold: Sequence[str],
    pred: Sequence[str],
    labels: Sequence[str],
    strict: Sequence[bool] | None = None,
    valid: Sequence[bool] | None = None,
) -> dict[str, Any]:
    n = len(gold)
    correct = np.array([g == p for g, p in zip(gold, pred, strict=True)])
    out: dict[str, Any] = {
        "n": n,
        "accuracy": round(float(correct.mean()), 4) if n else 0.0,
        # Restricting to `labels` means an INVALID prediction counts as a miss for the
        # gold class without inventing an extra "INVALID" class in the average.
        "macro_f1": round(float(f1_score(gold, pred, labels=list(labels), average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(gold, pred, labels=list(labels), average="weighted", zero_division=0)), 4),
    }
    if strict is not None:
        out["strict_accuracy"] = round(float(np.mean([s and c for s, c in zip(strict, correct, strict=True)])), 4)
    if valid is not None:
        out["valid_rate"] = round(float(np.mean(valid)), 4)

    present = [lab for lab in labels if lab in set(gold)]
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=present, zero_division=0)
    out["per_label"] = {
        lab: {"precision": round(float(pi), 4), "recall": round(float(ri), 4), "f1": round(float(fi), 4), "support": int(si)}
        for lab, pi, ri, fi, si in zip(present, p, r, f, s, strict=True)
    }
    out["top_confusions"] = top_confusions(gold, pred)
    return out


def group_accuracy(gold: Sequence[str], pred: Sequence[str], groups: Sequence[str]) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[bool]] = defaultdict(list)
    for g, p, grp in zip(gold, pred, groups, strict=True):
        buckets[grp].append(g == p)
    return {
        grp: {"n": len(v), "accuracy": round(float(np.mean(v)), 4)}
        for grp, v in sorted(buckets.items())
    }


def top_confusions(gold: Sequence[str], pred: Sequence[str], k: int = 10) -> list[dict[str, Any]]:
    pairs = Counter((g, p) for g, p in zip(gold, pred, strict=True) if g != p)
    return [{"gold": g, "pred": p, "count": c} for (g, p), c in pairs.most_common(k)]


def bootstrap_ci(correct: Sequence[bool], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for accuracy."""
    arr = np.asarray(correct, dtype=float)
    if len(arr) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[samples].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (round(float(lo), 4), round(float(hi), 4))


def paired_bootstrap_diff(
    correct_a: Sequence[bool], correct_b: Sequence[bool], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float]:
    """CI for accuracy(B) - accuracy(A), resampling *examples* so the pairing is kept."""
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = b[samples].mean(axis=1) - a[samples].mean(axis=1)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": round(float(b.mean() - a.mean()), 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return float(binomtest(min(only_a, only_b), n=n, p=0.5).pvalue)


def head_to_head(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare two systems example-by-example. Rows need `id`, `correct`, `label`, `pred`."""
    by_id_b = {r["id"]: r for r in rows_b}
    pairs = [(a, by_id_b[a["id"]]) for a in rows_a if a["id"] in by_id_b]
    ca = [a["correct"] for a, _ in pairs]
    cb = [b["correct"] for _, b in pairs]
    both = sum(x and y for x, y in zip(ca, cb, strict=True))
    only_a = sum(x and not y for x, y in zip(ca, cb, strict=True))
    only_b = sum(y and not x for x, y in zip(ca, cb, strict=True))
    neither = len(pairs) - both - only_a - only_b

    def brief(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
        return {"id": a["id"], "gold": a["label"], "a_pred": a["pred"], "b_pred": b["pred"],
                "a_raw": a["raw"], "b_raw": b["raw"], "text": a["input"][:400]}

    return {
        "n": len(pairs),
        "accuracy_a": round(float(np.mean(ca)), 4) if pairs else 0.0,
        "accuracy_b": round(float(np.mean(cb)), 4) if pairs else 0.0,
        "both_correct": both,
        "b_fixed_a": only_b,  # "helped": B right where A was wrong
        "b_broke_a": only_a,  # "hurt" / regressions: A right where B is wrong
        "both_wrong": neither,
        "mcnemar_p": round(mcnemar_exact(only_a, only_b), 6),
        "accuracy_diff": paired_bootstrap_diff(ca, cb, n_boot=n_boot, seed=seed) if pairs else {},
        "helped": [brief(a, b) for a, b in pairs if b["correct"] and not a["correct"]],
        "hurt": [brief(a, b) for a, b in pairs if a["correct"] and not b["correct"]],
    }
