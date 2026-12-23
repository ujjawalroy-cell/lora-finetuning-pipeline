"""Phase 1: turn raw LEDGAR parquet files into train/val/test JSONL.

Run it with:  lora-pipeline data --config configs/data.yaml

The pipeline is a funnel; every stage logs how many rows survive, so the dataset
card can say exactly where each example went:

    raw LEDGAR rows
      -> mapped onto our 23-category taxonomy   (drop labels we do not use)
      -> cleaned + length-filtered              (fix encoding, drop fragments/very long)
      -> exact duplicates removed               (identical text after normalisation)
      -> per-label candidate pool               (random, seeded)
      -> near-duplicates removed per label      (TF-IDF cosine >= threshold)
      -> N examples per label sampled
      -> near-duplicates removed across labels  (also catches label conflicts)
      -> stratified 80/10/10 split + leakage check

Each output record is in instruction-following format:
    {"instruction": <system prompt>, "input": <clause>, "output": <category>, ...metadata}
"""

from __future__ import annotations

import random
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from sklearn.feature_extraction.text import TfidfVectorizer

from lora_pipeline.config import DataConfig
from lora_pipeline.data.clean import clean_text, word_count
from lora_pipeline.data.dedupe import greedy_dedupe, leakage_report, make_vectorizer
from lora_pipeline.data.split import stratified_split
from lora_pipeline.task import Taxonomy, build_system_prompt, normalise
from lora_pipeline.utils import now_iso, sha256_file, write_json, write_jsonl

console = Console()

# LEDGAR's 100 label names, in the order of its integer class ids.
LEDGAR_LABELS = (
    "Adjustments;Agreements;Amendments;Anti-Corruption Laws;Applicable Laws;Approvals;"
    "Arbitration;Assignments;Assigns;Authority;Authorizations;Base Salary;Benefits;"
    "Binding Effects;Books;Brokers;Capitalization;Change In Control;Closings;"
    "Compliance With Laws;Confidentiality;Consent To Jurisdiction;Consents;Construction;"
    "Cooperation;Costs;Counterparts;Death;Defined Terms;Definitions;Disability;Disclosures;"
    "Duties;Effective Dates;Effectiveness;Employment;Enforceability;Enforcements;"
    "Entire Agreements;Erisa;Existence;Expenses;Fees;Financial Statements;Forfeitures;"
    "Further Assurances;General;Governing Laws;Headings;Indemnifications;Indemnity;"
    "Insurances;Integration;Intellectual Property;Interests;Interpretations;Jurisdictions;"
    "Liens;Litigations;Miscellaneous;Modifications;No Conflicts;No Defaults;No Waivers;"
    "Non-Disparagement;Notices;Organizations;Participations;Payments;Positions;Powers;"
    "Publicity;Qualifications;Records;Releases;Remedies;Representations;Sales;Sanctions;"
    "Severability;Solvency;Specific Performance;Submission To Jurisdiction;Subsidiaries;"
    "Successors;Survival;Tax Withholdings;Taxes;Terminations;Terms;Titles;"
    "Transactions With Affiliates;Use Of Proceeds;Vacations;Venues;Vesting;"
    "Waiver Of Jury Trials;Waivers;Warranties;Withholdings"
).split(";")
assert len(LEDGAR_LABELS) == 100


def download(cfg: DataConfig) -> dict[str, Path]:
    """Fetch the LEDGAR parquet files once; later runs reuse the local copy."""
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split in cfg.source_splits:
        path = cfg.raw_dir / f"ledgar_{split}.parquet"
        if not path.exists():
            console.print(f"downloading LEDGAR {split} -> {path}")
            urllib.request.urlretrieve(cfg.parquet_urls[split], path)
        paths[split] = path
    return paths


def load_candidates(cfg: DataConfig, taxonomy: Taxonomy, funnel: dict[str, int]) -> pd.DataFrame:
    frames = []
    for split, path in download(cfg).items():
        df = pd.read_parquet(path)
        df["source_split"] = split
        df["source_index"] = np.arange(len(df))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    funnel["raw_rows"] = len(df)

    mapping = taxonomy.source_to_label()
    df["source_label"] = df["label"].map(lambda i: LEDGAR_LABELS[int(i)])
    df = df[df["source_label"].isin(mapping)].copy()
    df["label"] = df["source_label"].map(mapping)
    funnel["in_taxonomy"] = len(df)

    df["text"] = df["text"].map(clean_text)
    df["n_words"] = df["text"].map(word_count)
    df = df[(df["n_words"] >= cfg.min_words) & (df["n_words"] <= cfg.max_words)]
    funnel["after_length_filter"] = len(df)

    # Exact duplicates. If the *same* text carries two different labels, the label is
    # unreliable, so we drop every copy instead of keeping an arbitrary one.
    df["norm"] = df["text"].map(normalise)
    labels_per_text = df.groupby("norm")["label"].nunique()
    conflicting = set(labels_per_text[labels_per_text > 1].index)
    funnel["exact_dupes_with_conflicting_labels"] = int(df["norm"].isin(conflicting).sum())
    df = df[~df["norm"].isin(conflicting)]
    df = df.drop_duplicates("norm")
    funnel["after_exact_dedupe"] = len(df)
    return df.reset_index(drop=True)


def select_examples(
    df: pd.DataFrame, cfg: DataConfig, taxonomy: Taxonomy, funnel: dict[str, int]
) -> tuple[pd.DataFrame, TfidfVectorizer]:
    rng = random.Random(cfg.seed)
    vectorizer = make_vectorizer().fit(df["text"])

    picked = []
    shortfalls = {}
    for label in taxonomy.labels:
        pool = df[df["label"] == label]
        order = list(pool.index)
        rng.shuffle(order)
        pool = pool.loc[order[: cfg.candidate_pool_per_label]]
        keep = greedy_dedupe(vectorizer.transform(pool["text"]), cfg.dedupe_threshold)
        chosen = pool.iloc[keep[: cfg.examples_per_label]]
        if len(chosen) < cfg.examples_per_label:
            shortfalls[label] = len(chosen)
        picked.append(chosen)
    sel = pd.concat(picked)
    funnel["sampled_after_within_label_dedupe"] = len(sel)

    # Second pass over the selected examples only, with a vectorizer refit on them.
    # It catches near-duplicates *across* labels (an "Amendments" clause that is really
    # an amendments-and-waivers clause), and because IDF weights depend on the corpus,
    # it makes the guarantee hold under the exact vectorizer the leakage check uses.
    order = list(sel.index)
    rng.shuffle(order)
    sel = sel.loc[order]
    final_vectorizer = make_vectorizer().fit(sel["text"])
    keep = greedy_dedupe(final_vectorizer.transform(sel["text"]), cfg.dedupe_threshold)
    funnel["removed_in_final_dedupe_pass"] = len(sel) - len(keep)
    sel = sel.iloc[keep]
    funnel["final"] = len(sel)
    if shortfalls:
        console.print(f"[yellow]labels below target size:[/] {shortfalls}")
    return sel.reset_index(drop=True), final_vectorizer


def to_record(row: pd.Series, instruction: str, family: str) -> dict[str, Any]:
    return {
        "id": f"ledgar-{row['source_split']}-{int(row['source_index'])}",
        "instruction": instruction,
        "input": row["text"],
        "output": row["label"],
        "label": row["label"],
        "family": family,
        "source_label": row["source_label"],
        "n_words": int(row["n_words"]),
    }


def build(cfg: DataConfig) -> dict[str, Any]:
    taxonomy = Taxonomy.load(cfg.taxonomy_path)
    funnel: dict[str, int] = {}

    df = load_candidates(cfg, taxonomy, funnel)
    sel, vectorizer = select_examples(df, cfg, taxonomy, funnel)

    idx = stratified_split(sel["label"].tolist(), cfg.split_ratios, cfg.seed)
    instruction = build_system_prompt(taxonomy)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    split_texts: dict[str, list[str]] = {}
    files = {}
    per_label: dict[str, dict[str, int]] = {}
    for name, rows in idx.items():
        part = sel.iloc[rows]
        records = [to_record(r, instruction, taxonomy.family_of(r["label"])) for _, r in part.iterrows()]
        path = cfg.out_dir / f"{name}.jsonl"
        write_jsonl(path, records)
        files[name] = {"path": path.as_posix(), "rows": len(records), "sha256": sha256_file(path)}
        split_texts[name] = part["text"].tolist()
        per_label[name] = dict(Counter(part["label"]))

    # Verify the leakage guarantee after splitting instead of assuming it. Expect
    # n_at_or_above_threshold == 0 for every pair of splits.
    leakage = leakage_report(vectorizer, split_texts, cfg.dedupe_threshold)
    leakage.update(
        leakage_report(
            vectorizer, {"val": split_texts["val"], "test": split_texts["test"]},
            cfg.dedupe_threshold, reference="val",
        )
    )

    words = sel["n_words"]
    stats = {
        "created_at": now_iso(),
        "source": "LEDGAR (LexGLUE, coastalcph/lex_glue, CC BY 4.0)",
        "config": cfg.model_dump(mode="json"),
        "funnel": funnel,
        "files": files,
        "n_labels": len(taxonomy.labels),
        "per_label": {lab: {s: per_label[s].get(lab, 0) for s in idx} for lab in taxonomy.labels},
        "per_family": dict(Counter(taxonomy.family_of(lab) for lab in sel["label"])),
        "source_labels": dict(Counter(sel["source_label"])),
        "words": {
            "mean": round(float(words.mean()), 1),
            "median": float(words.median()),
            "p95": float(np.quantile(words, 0.95)),
            "max": int(words.max()),
        },
        "leakage": leakage,
    }
    write_json(cfg.out_dir / "stats.json", stats)
    return stats
