# 1. Building the training dataset (Phase 1)

```bash
lora-pipeline data --config configs/data.yaml      # ~25 seconds, CPU only
```

Code: `lora_pipeline/data/` (`build.py` orchestrates; `clean.py`, `dedupe.py`,
`split.py` do one job each) and `lora_pipeline/task.py` (taxonomy + prompt).
Output: `data/processed/{train,val,test}.jsonl` and `data/processed/stats.json`.

---

## 1.1 Choosing the task: narrow, measurable, and *not already solved*

The brief asks for "a narrow, well-defined task where you can demonstrate clear
improvement over the base model". The second half matters more than it sounds.

**The source data.** [LEDGAR](https://aclanthology.org/2020.lrec-1.155/) (part of the
LexGLUE benchmark): 80,000 provisions from contracts filed with the US SEC, each
labelled with one of 100 categories taken from the provision's section heading.
It is public (CC BY 4.0), written by real drafters, and labelled at scale. We download
it as parquet from the Hugging Face Hub (`coastalcph/lex_glue`, config `ledgar`).

**First attempt, and why it was thrown away.** The first taxonomy had 23 coarse,
clearly distinct categories (Governing Law, Notices, Severability, Insurance, ...),
each with a one-line definition in the prompt. Before training anything, we measured
the base model on the validation split: **88.7% accuracy zero-shot**. Coarse clause
types are common knowledge, so a fine-tune could add a few points at best. That is not
a demonstration of anything.

> Lesson: always measure the base model *before* you build the training pipeline
> around a task. A task the base model already solves is a bad fine-tuning target.

**The final taxonomy** (`configs/taxonomy.yaml`): 40 categories in 7 families. It keeps
the easy boilerplate and adds two families whose boundaries are drafting conventions:

- **representations & warranties** (11 categories): Organization & Existence,
  Authority, Authorizations, Enforceability, No Conflicts, Consents & Approvals,
  Compliance with Laws, Financial Statements, Solvency, Capitalization, Brokers. In a
  credit agreement these sit next to each other and share vocabulary ("duly
  authorized", "power and authority", "legal, valid and binding");
- **employment** (4): Base Salary, Benefits, Vacations, Non-Disparagement;
- plus financial (Taxes vs Withholding, Costs & Expenses, Use of Proceeds), risk
  allocation, term & termination, dispute resolution and general provisions.

Measured again: the base model scores **78.3%** on validation, and only **63%** on the
representations & warranties and financial families, with errors that are exactly the
conventions (Authorizations -> "Organization & Existence", Withholding -> "Taxes",
Vacations -> "Benefits"). That is headroom fine-tuning can plausibly close.

**Merging and excluding LEDGAR labels.** LEDGAR's labels are headings, so the same
idea appears under several names. Where two headings are true synonyms we merge them
(`sources:` in the YAML lists every LEDGAR label behind a category), e.g.
`Indemnification <- [Indemnifications, Indemnity]`. Where a heading is noisy we
exclude it entirely. We looked at random samples of every candidate label first:

| excluded | why |
|---|---|
| Jurisdictions | many examples are governing-law clauses, not forum clauses |
| Integration | mixes "entire agreement" clauses with securities-law offering integration |
| Modifications | mixes amendment clauses with no-waiver / cumulative-remedies clauses |
| Litigations | mixes no-litigation reps, notice covenants and litigation cost allocation |
| Representations, Warranties, General, Miscellaneous, Terms | catch-all headings |

## 1.2 The prompt is part of the dataset

`task.build_system_prompt` lists the 40 category names; `task.build_messages` adds the
clause as the user message. The prompt lists names only, not the definitions, for two
reasons:

1. it is the standard zero-shot setup for LEDGAR, so the baseline is the usual one;
2. the system prompt is repeated in *every* training example. With definitions it was
   ~450 tokens and training cost ~30 min/epoch; without, training examples average 360
   tokens (95th percentile 474, max 579).

The definitions are still used: by the LLM judge (which is not the model under test)
and in this documentation.

Each record is stored in the instruction-following format the brief asks for:

```json
{"id": "ledgar-train-54250",
 "instruction": "You are a contracts analyst. Classify the contract clause provided by the user into exactly one of these categories:\n- Governing Law\n- Jurisdiction & Venue\n...",
 "input": "This Agreement shall be construed and enforced under and be governed in all respects by the laws of the State of Texas, without regard to the conflict of laws principles thereof.",
 "output": "Governing Law",
 "label": "Governing Law", "family": "dispute_resolution", "source_label": "Governing Laws", "n_words": 31}
```

(A real record from `train.jsonl`. `python scripts/trace_example.py ledgar-train-54250`
follows it through every stage of the pipeline: raw row, cleaning, chat template,
tokens and loss mask, and each model's answer.)

`instruction` = system message, `input` = clause, `output` = target answer. The
training script refuses to run if a record's `instruction` differs from what the
current taxonomy would produce. That catches the classic mistake of editing the
taxonomy and training on stale data.

## 1.3 The funnel: clean, filter, de-duplicate, sample

`build.py` is a funnel, and `stats.json` records how many rows survive each stage:

| stage | rows | what happens |
|---|---:|---|
| raw_rows | 60,000 | LEDGAR's train split (we never touch its validation/test splits) |
| in_taxonomy | 39,575 | keep rows whose label maps onto one of our 40 categories |
| after_length_filter | 33,767 | `clean_text`, then keep 15 to 200 words |
| after_exact_dedupe | 32,932 | drop identical texts (after normalisation); drop *all* copies of a text that carries two labels (2 rows) |
| sampled_after_within_label_dedupe | 1,800 | per category: shuffle, look at 600 candidates, near-duplicate filter, keep 45 |
| final | 1,797 | a last near-duplicate pass across categories removed 3 |

These are the numbers from `data/processed/stats.json`; rerunning with the same
config and seed reproduces them exactly. The final clauses average 87 words (median
79, 95th percentile 181).

**Cleaning** (`clean.py`). LEDGAR was extracted from HTML filings and carries three
kinds of artefact, measured on the 60,000 raw training rows:

| artefact | share of clauses | raw (real example) | cleaned |
|---|---:|---|---|
| non-breaking space U+00A0 | 29% | `SECTION\xa05-1401` | `SECTION 5-1401` |
| typographic quotes U+2019, U+201C/D | 26% / 14% | `Exhibit\xa0“B” .` | `Exhibit "B".` |
| space before punctuation (where an HTML tag was removed) | 12% | `principles thereof .` | `principles thereof.` |

Fine-tuning copies the quirks of its data, so this matters more than it would for
prompting.

> A mistake worth learning from: while exploring the data in a Windows terminal, the
> non-breaking spaces and curly quotes were *displayed* as `�`, which looked like
> encoding damage (U+FFFD), and the first version of this doc said so. Counting the
> actual code points showed LEDGAR contains no U+FFFD at all. Inspect characters with
> `repr()` or `ascii()` before you write a cleaning rule for them.

**Length filter.** Fragments under 15 words carry too little signal; clauses over 200
words are rare (95th percentile) and make every batch slower.

**Balanced sampling.** 45 examples per category instead of LEDGAR's natural
distribution (Governing Laws alone has 3,167 rows). Balanced data makes the per-category
evaluation meaningful (every category has 4-5 test examples) and stops the model from
learning "when unsure, say Governing Law". The cost is that accuracy on a balanced test
set is not accuracy on the natural mix of clauses; we say so in the report.

## 1.4 Data leakage, and how we rule it out

Contracts are boilerplate. "This Agreement may be executed in counterparts, each of
which shall be deemed an original" appears hundreds of times with trivial edits. If one
copy lands in train and a near-copy in test, the test set measures memory, not skill.
The brief calls this out explicitly: *ensure no data leakage between splits, especially
if examples were derived from the same source documents.*

LEDGAR does not record which filing a clause came from, so we cannot group by document.
We compare the texts instead (`dedupe.py`):

1. **TF-IDF vectors** over words and word pairs; rows are L2-normalised, so the dot
   product of two rows *is* their cosine similarity (1.0 = same words).
2. **Greedy de-duplication**: walk the clauses in random order and keep one only if its
   similarity to everything already kept is below `dedupe_threshold` (0.85).
3. After that, every pair of kept clauses is below 0.85, so *any* split of them is free
   of near-duplicates at that threshold.

Then we **verify** instead of trusting: `leakage_report` finds each validation and
test clause's nearest neighbour in train and reports the maximum, the 99th percentile
and the count at or above the threshold. The count must be 0, and a unit test
(`tests/test_data_pipeline.py`) fails the build if it is not. For the committed data:

| pair | max similarity | p99 | at or above 0.85 |
|---|---:|---:|---:|
| validation vs train | 0.842 | 0.832 | 0 |
| test vs train | 0.838 | 0.803 | 0 |
| test vs validation | 0.739 | 0.679 | 0 |

A real bug this caught: the first version de-duplicated with a vectorizer fitted on
all 29,000 candidates, but checked leakage with one fitted on the final 1,953
examples. IDF weights depend on the corpus, so the same pair scored 0.84 under one and
0.89 under the other, and the check found 3 leaks. The fix is in `select_examples`:
the final de-duplication pass and the leakage check share one vectorizer.

Why 0.85? Below ~0.8, legitimately different clauses that share standard phrasing
("shall be governed by the laws of the State of New York" vs "...of Delaware") start to
be treated as duplicates and categories run out of examples. Above ~0.9, trivial edits
(party names, section numbers) slip through.

## 1.5 Splitting 80/10/10

`split.py` uses scikit-learn's `train_test_split` twice with `stratify=labels`, so each
category keeps its share in every split: ~36 train, ~4.5 validation, ~4.5 test.

| split | rows | used for |
|---|---:|---|
| train | 1,437 | the optimiser |
| val | 180 | early stopping, choosing the checkpoint, choosing the sweep winner, judge calibration |
| test | 180 | the final numbers, once. Never used to tune anything |

> The test set is sacred. If you look at test accuracy, change a hyperparameter, and
> look again, the test set has become a second validation set and its number is
> optimistic. In this repo only `lora-pipeline eval` reads `test.jsonl`, after the
> sweep has already picked its winner on validation accuracy.

## 1.6 The handcrafted challenge set

`data/benchmark/challenge.jsonl` holds 40 clauses written by hand (not taken from
LEDGAR), each tagged with the failure mode it probes:

| challenge_type | n | example idea |
|---|---:|---|
| `confusable` | 10 | an Authority rep vs an Authorizations rep; Withholding vs Taxes; Survival vs Termination |
| `plain_english` | 8 | "If a judge decides one part of this deal can't be enforced, we drop that part" (Severability) |
| `distractor_keywords` | 7 | a Severability clause that mentions "jurisdiction" and "governing law" |
| `short` | 5 | "Delaware law governs this Agreement." |
| `noisy_format` | 5 | section numbers, line breaks, ALL CAPS, spaces before punctuation |
| `long_multi_topic` | 5 | an indemnity clause that also talks about notice and expenses |

The test split tells us how well the model does on clauses like its training data.
The challenge set tells us where it breaks: `plain_english` in particular is a
distribution shift (none of the training data is informal), so a model that learned
surface patterns instead of meaning will drop there. Each record has a `note`
explaining what makes it hard.

## 1.7 Adapting this phase to your own domain

1. Write your categories in a `taxonomy.yaml` (name, family, definition, and the source
   labels they come from).
2. Replace `load_candidates` in `build.py` with a loader for your raw data that returns
   a DataFrame with `text` and `label` columns.
3. Keep everything else (cleaning hooks, de-duplication, stratified split, leakage
   check), then **measure the base model on your validation split before training**.

Next: [02-training.md](02-training.md).
