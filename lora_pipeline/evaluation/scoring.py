"""Turn raw model outputs into scored prediction rows plus a metrics summary.

Shared by the post-training validation check and the evaluation harness, so a
"correct" answer means the same thing everywhere.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from lora_pipeline.evaluation.metrics import classification_metrics, group_accuracy
from lora_pipeline.task import Taxonomy, parse_label

# Optional per-example fields that, when present, get their own accuracy breakdown.
GROUP_FIELDS = ("family", "challenge_type")


def score(
    rows: Sequence[dict[str, Any]],
    outputs: Sequence[str],
    taxonomy: Taxonomy,
    extras: Sequence[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    preds: list[dict[str, Any]] = []
    for i, (row, raw) in enumerate(zip(rows, outputs, strict=True)):
        parsed = parse_label(raw, taxonomy)
        rec = {
            "id": row["id"],
            "input": row["input"],
            "label": row["label"],
            "family": row.get("family") or taxonomy.family_of(row["label"]),
            "raw": raw,
            "pred": parsed.label,
            "valid": parsed.valid,
            "strict": parsed.strict,
            "correct": parsed.label == row["label"],
        }
        if "challenge_type" in row:
            rec["challenge_type"] = row["challenge_type"]
        if extras:
            rec.update(extras[i])
        preds.append(rec)

    gold = [p["label"] for p in preds]
    pred = [p["pred"] for p in preds]
    metrics = classification_metrics(
        gold, pred, taxonomy.labels, strict=[p["strict"] for p in preds], valid=[p["valid"] for p in preds]
    )
    for field in GROUP_FIELDS:
        if all(field in p for p in preds):
            metrics[f"by_{field}"] = group_accuracy(gold, pred, [p[field] for p in preds])
    return preds, metrics
