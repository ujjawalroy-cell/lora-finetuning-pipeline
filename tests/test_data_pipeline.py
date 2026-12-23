"""Cleaning, de-duplication, splitting and the leakage check."""

from collections import Counter

import numpy as np

from lora_pipeline.data.clean import clean_text, word_count
from lora_pipeline.data.dedupe import greedy_dedupe, leakage_report, make_vectorizer
from lora_pipeline.data.split import stratified_split


def test_clean_text_fixes_html_extraction_artifacts():
    # The three artefacts actually found in LEDGAR (real examples from the train split).
    assert clean_text("INCLUDING SECTION\xa05-1401 OF THE") == "INCLUDING SECTION 5-1401 OF THE"
    assert clean_text("as set forth in Exhibit\xa0“B” .") == 'as set forth in Exhibit "B".'
    assert clean_text("the conflict of laws principles thereof .") == "the conflict of laws principles thereof."
    assert clean_text("attorneys’ fees") == "attorneys' fees"
    assert clean_text("  a \n\t b  ,c ") == "a b,c"
    assert word_count("one two  three") == 3


def test_clean_text_guards_against_replacement_characters():
    # Not present in LEDGAR, but common in other scraped corpora.
    assert clean_text("the Executive�s heirs") == "the Executive's heirs"
    assert clean_text("(the � Code �)") == "(the Code)"


def test_greedy_dedupe_removes_near_copies_only():
    texts = [
        "This Agreement may be executed in counterparts, each of which is an original.",
        "This Agreement may be executed in counterparts, each of which shall be an original.",
        "All notices shall be in writing and delivered by courier to the addresses below.",
        "The Borrower shall use the proceeds of the Loans for working capital purposes.",
    ]
    vec = make_vectorizer().fit(texts)
    kept = greedy_dedupe(vec.transform(texts), threshold=0.6)
    assert kept == [0, 2, 3]


def test_greedy_dedupe_guarantees_pairwise_threshold():
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(30)]
    texts = [" ".join(rng.choice(vocab, size=12)) for _ in range(80)]
    texts += texts[:10]  # exact duplicates must go
    vec = make_vectorizer().fit(texts)
    m = vec.transform(texts)
    kept = greedy_dedupe(m, threshold=0.7)
    sims = (m[kept] @ m[kept].T).toarray()
    np.fill_diagonal(sims, 0)
    assert sims.max() < 0.7


def test_stratified_split_keeps_label_proportions():
    labels = ["A"] * 40 + ["B"] * 40 + ["C"] * 20
    idx = stratified_split(labels, (0.8, 0.1, 0.1), seed=1)
    assert sorted(idx["train"] + idx["val"] + idx["test"]) == list(range(100))
    test_counts = Counter(labels[i] for i in idx["test"])
    assert test_counts == {"A": 4, "B": 4, "C": 2}


def test_leakage_report_flags_copies():
    train = ["the parties agree to arbitrate all disputes in new york", "notices go to the address below"]
    test = ["the parties agree to arbitrate all disputes in new york", "salary is paid monthly"]
    vec = make_vectorizer().fit(train + test)
    rep = leakage_report(vec, {"train": train, "test": test}, threshold=0.85)
    assert rep["test_vs_train"]["n_at_or_above_threshold"] == 1
    assert rep["test_vs_train"]["max"] >= 0.99


def test_built_dataset_is_leakage_free_and_balanced(root):
    """Guards the committed data/processed files (skipped until `lora-pipeline data` has run)."""
    import json

    import pytest

    stats_path = root / "data" / "processed" / "stats.json"
    if not stats_path.exists():
        pytest.skip("dataset not built")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    for pair in stats["leakage"].values():
        assert pair["n_at_or_above_threshold"] == 0
    totals = [sum(v.values()) for v in stats["per_label"].values()]
    assert min(totals) >= 0.9 * max(totals)
