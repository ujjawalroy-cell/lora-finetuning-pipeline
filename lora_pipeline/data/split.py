"""Stratified train / validation / test split.

"Stratified" means every label keeps the same proportions in each split. With ~85
examples per label and an 80/10/10 split, each category gets ~68 training examples
and ~8-9 validation and test examples, so no category can vanish from the test set by
bad luck.

The three splits have different jobs:
- train: the only data the optimiser ever sees.
- val:   used *during* development: early stopping, and picking the winning
         hyperparameters in the sweep.
- test:  touched once, at the end, to report numbers. Because we never tune against
         it, its accuracy is an honest estimate of performance on unseen clauses.
"""

from __future__ import annotations

from collections.abc import Sequence

from sklearn.model_selection import train_test_split


def stratified_split(
    labels: Sequence[str], ratios: tuple[float, float, float], seed: int
) -> dict[str, list[int]]:
    """Return row indices for each split, stratified by label."""
    idx = list(range(len(labels)))
    train_r, val_r, test_r = ratios
    train_idx, rest_idx = train_test_split(
        idx, test_size=val_r + test_r, stratify=labels, random_state=seed
    )
    rest_labels = [labels[i] for i in rest_idx]
    val_idx, test_idx = train_test_split(
        rest_idx,
        test_size=test_r / (val_r + test_r),
        stratify=rest_labels,
        random_state=seed,
    )
    return {"train": sorted(train_idx), "val": sorted(val_idx), "test": sorted(test_idx)}
