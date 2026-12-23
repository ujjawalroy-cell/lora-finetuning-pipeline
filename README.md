# LoRA Fine-Tuning Pipeline: Contract-Clause Classification

An end-to-end, reproducible pipeline that takes a domain dataset (contract clauses from
SEC filings), fine-tunes **Llama 3.1 8B Instruct** with **QLoRA** on a single 16 GB
consumer GPU, evaluates the result against the base model (and against a retrieval
few-shot baseline) on task benchmarks, an LLM judge and general-capability benchmarks,
and serves the adapter behind an **A/B comparison API**, with every run tracked in MLflow.

<!-- RESULTS:START -->
**Result (held-out test set, 180 clauses, 40 categories):**

| system | accuracy (95% CI) | macro-F1 | prompt tokens/call |
|---|---|---:|---:|
| Llama 3.1 8B, zero-shot | 77.8% (71.7-83.9) | 0.761 | 359 |
| Llama 3.1 8B + 5 retrieved examples (RAG baseline) | 91.1% (86.7-95.0) | 0.906 | 959 |
| **Llama 3.1 8B + LoRA adapter (this project)** | **90.6% (86.1-95.0)** | **0.904** | **359** |

Fine-tuning fixed 27 of the base model's test errors and introduced 4 (McNemar p = 3.4e-5);
the gains are concentrated in representations & warranties (66% -> 88%) and financial clauses
(53% -> 82%). It **matches** the retrieval few-shot baseline (p = 1.0) at 2.7x fewer prompt
tokens per call. Adapter: rank 8 on q/v projections, 3.4M trainable parameters, 13.6 MB.
Details and caveats: [docs/05-results.md](docs/05-results.md) and `reports/experiment_report.md`.
<!-- RESULTS:END -->

![Accuracy by contract family for the base model, the retrieval baseline and the fine-tuned model](reports/figures/accuracy_by_group.png)

Trained weights are not stored in this repository; `lora-pipeline sweep` recreates them.

Everything is explained step by step in [`docs/`](docs/): start with
[00-concepts.md](docs/00-concepts.md) if LoRA/QLoRA are new to you.

---

## Contents

- [What the pipeline does](#what-the-pipeline-does)
- [Tech stack](#tech-stack)
- [Setup](#setup)
- [Run it](#run-it)
- [Repository layout](#repository-layout)
- [Learning path through the code](#learning-path-through-the-code)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Data and licences](#data-and-licences)

## What the pipeline does

```
 LEDGAR (60k SEC contract clauses)
        |  lora-pipeline data        clean -> filter -> de-duplicate -> balance -> 80/10/10 split -> leakage check
        v
 data/processed/{train,val,test}.jsonl   +  data/benchmark/challenge.jsonl (40 handcrafted edge cases)
        |  lora-pipeline sweep       7 QLoRA runs (rank / learning rate / epochs), MLflow tracking,
        v                            early stopping, best checkpoint by val loss, winner by val accuracy
 outputs/runs/<run>/adapter/   ->  outputs/best_run.json
        |  lora-pipeline eval        base zero-shot vs base + 5 retrieved examples vs fine-tuned
        |  lora-pipeline judge       blind pairwise LLM judge (calibrated first)
        |  lora-pipeline forgetting  lm-eval-harness: ARC-Easy, HellaSwag, WinoGrande, IFEval
        v
 reports/{eval,judge,forgetting}/
        |  lora-pipeline export      14 MB adapter + model card + checksums (+ Ollama Modelfiles)
        |  lora-pipeline hf-serve    OpenAI-compatible server: one base, adapter on/off per request
        |  lora-pipeline serve       A/B API: one clause in, both models' answers out
        |  lora-pipeline bench       latency p50/p95, tokens/s, max concurrency
        v
 reports/experiment_report.md        (lora-pipeline report: every number read from the JSON above)
```

The task: classify a contract clause into one of **40 categories** in 7 families
(dispute resolution, general provisions, term & termination, risk allocation,
representations & warranties, financial, employment). The categories follow
*drafting conventions*: "Authority" (power to sign), "Authorizations" (board approval)
and "Enforceability" (valid and binding) are different headings in practice but read
alike. That is the kind of knowledge fine-tuning adds and a general model lacks.

## Tech stack

| component | brief | used here | why |
|---|---|---|---|
| language | Python 3.11+ | Python 3.12 | best-supported version across the ML libraries |
| base model | Llama 3 8B or Mistral 7B | **Llama 3.1 8B Instruct** (`unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`) | Llama 3 family; ungated 4-bit mirror (5.7 GB download, no HF token); same weights as Ollama's `llama3.1:8b` |
| fine-tuning | Hugging Face PEFT + TRL | PEFT 0.21 `LoraConfig` + TRL 1.17 `SFTTrainer` | completion-only loss on prompt/completion data, built in |
| training | Unsloth or QLoRA | **QLoRA** (bitsandbytes NF4 + double quant + bf16 compute + paged 8-bit AdamW) | portable (Windows + Linux); Unsloth would be faster on Linux but needs Triton |
| dataset | custom domain-specific | LEDGAR (LexGLUE) curated to 1,797 examples + 40 handcrafted challenge clauses | real expert-written contracts, public licence |
| evaluation | custom + lm-eval-harness | custom harness (McNemar, bootstrap CIs, per-family, helped/hurt) + LLM judge + lm-eval-harness 0.4.13 | |
| tracking | W&B or MLflow | **MLflow 3.18** (local SQLite) by default, W&B supported | no account needed; `tracking.backend: wandb` to switch |
| deployment | vLLM or Ollama | **`hf-serve`** multi-LoRA OpenAI-compatible server (verified) + vLLM v0.33 compose profile (not run here); Ollama hosts the judge | Ollama 0.40 rejects LoRA adapters (`ADAPTER`); merging is documented. vLLM is the production path |

## Setup

Requirements: an NVIDIA GPU with >= 12 GB VRAM for training (developed on an RTX 5060
Ti 16 GB), ~25 GB of disk, and [Ollama](https://ollama.com) for the LLM judge.

```bash
uv venv --python 3.12 .venv        # or: python -m venv .venv
```

```bash
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

```bash
pip install -e ".[train,eval,serve,dev]" -c requirements-lock.txt
```

```bash
ollama pull gemma4:26b
```

`gemma4:26b` is the judge model; any strong non-Llama model works, or GPT-4o via
`judge.base_url`. The base model is downloaded from the Hugging Face Hub on the
first training run. If `uv` fails with a hardlink error on Windows, set
`UV_LINK_MODE=copy`.

Check the install without a GPU:

```bash
pytest -q
```

## Run it

```bash
lora-pipeline data                                   # Phase 1  (~25 s)
lora-pipeline train --config configs/train/smoke.yaml  # 2-minute sanity check of the GPU path
lora-pipeline sweep                                  # Phase 2  (~3 h on a 16 GB card; resumable)
lora-pipeline eval                                   # Phase 3  (~5 min)
lora-pipeline forgetting                             # Phase 3  (~30 min)
lora-pipeline judge                                  # Phase 3  (needs Ollama + the judge model; GPU free)
lora-pipeline export                                 # Phase 4  (writes artifacts/ledgar-clause-lora/)
lora-pipeline hf-serve                               # Phase 4  base + adapter, OpenAI API on :8001 (keep running)
lora-pipeline serve                                  # Phase 4  A/B demo -> http://127.0.0.1:8000
lora-pipeline bench                                  # Phase 4  against hf-serve
lora-pipeline report                                 # Phase 5  -> reports/experiment_report.md
```

Or everything in order: `scripts/run_all.ps1` (Windows) / `scripts/run_all.sh`.
After your own runs, browse the experiment tracking with `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.
Every command takes `--config` and repeatable `--set key=value` overrides, e.g.
`lora-pipeline train --set lora.r=32 --set lora.alpha=64 --set run_name=r32`.

Containers (serving stack, MLflow UI, vLLM, training image): see
[docs/06-packaging-and-portfolio.md](docs/06-packaging-and-portfolio.md#62-containers).

## Repository layout

```
configs/
  taxonomy.yaml          the 40 categories: name, family, definition, LEDGAR source labels
  data.yaml              Phase 1: sampling, length filter, de-dup threshold, split, seed
  train/base.yaml        Phase 2: model, LoRA, optimiser, early stopping, tracking
  train/smoke.yaml       10-step sanity run
  sweep.yaml             Phase 2: the 7 sweep runs (one factor at a time)
  eval.yaml              Phase 3: systems, datasets, judge, forgetting tasks
  deploy.yaml            Phase 4: export, A/B server, benchmark
lora_pipeline/
  task.py                THE task definition: taxonomy, prompt template, output parser
  config.py              Pydantic models for every YAML file + --set overrides
  llm_client.py          async OpenAI-compatible client (Ollama / vLLM / OpenAI)
  utils.py               JSONL I/O, hashing, environment snapshot
  cli.py                 `lora-pipeline <command>`
  data/                  build.py (funnel), clean.py, dedupe.py (near-dups + leakage), split.py
  training/              train.py (QLoRA run), model_loading.py (4-bit), tracking.py, sweep.py
  evaluation/            evaluate.py (harness), metrics.py, scoring.py, hf_generate.py,
                         retrieval.py (few-shot baseline), judge.py, forgetting.py
  serving/               export.py, app.py (+ static/index.html), bench.py
  reporting/report.py    experiment report + figures
data/
  processed/             train/val/test JSONL + stats.json (committed: the evidence)
  benchmark/challenge.jsonl   40 handcrafted edge cases
outputs/runs/<run>/      config.yaml, metrics.json, manifest.json, log_history.json (adapter weights are not committed)
reports/                 sweep/, eval/, judge/, forgetting/, serving/, experiment_report.md, figures/
artifacts/               the packaged adapter (export)
docker/, docker-compose.yml, scripts/, tests/, docs/
```

## Learning path through the code

| step | read | then run |
|---|---|---|
| 0 | [docs/00-concepts.md](docs/00-concepts.md): fine-tuning vs RAG, LoRA maths with this model's numbers, QLoRA, chat templates | |
| 1 | [docs/01-dataset.md](docs/01-dataset.md), `task.py`, `data/build.py`, `data/dedupe.py` | `lora-pipeline data` |
| 2 | [docs/02-training.md](docs/02-training.md), `training/train.py`, `training/sweep.py` | `lora-pipeline train --config configs/train/smoke.yaml` |
| 3 | [docs/03-evaluation.md](docs/03-evaluation.md), `evaluation/evaluate.py`, `metrics.py`, `judge.py` | `lora-pipeline eval --limit 20` |
| 4 | [docs/04-serving.md](docs/04-serving.md), `serving/app.py`, `serving/bench.py` | `lora-pipeline serve` |
| 5 | [docs/05-results.md](docs/05-results.md): what happened and what it means | `lora-pipeline report` |
| 6 | [docs/06-packaging-and-portfolio.md](docs/06-packaging-and-portfolio.md): containers, reproducibility | |

Every module starts with a docstring explaining *why* it exists and what the tricky
parts are; the comments explain decisions rather than restating code.

## Design decisions

- **Measure the base model before building around a task.** The first 23-category
  taxonomy was dropped when the base model scored 88.7% zero-shot on it
  ([docs/01-dataset.md](docs/01-dataset.md#11-choosing-the-task-narrow-measurable-and-not-already-solved)).
- **One prompt, built in one place** (`task.build_messages`) for training, evaluation,
  the judge's inputs and serving. The base vs fine-tuned comparison differs only in the adapter.
- **Same weights for both arms.** The `hf` evaluation backend loads the 4-bit base once and
  toggles the adapter with `disable_adapter()`.
- **Completion-only loss**: the long system prompt is not graded, only the answer.
- **Near-duplicate removal before splitting**, and a leakage check after it that a unit test enforces.
- **Model selection on validation accuracy, never test**; validation loss only picks the
  checkpoint within a run.
- **A no-training baseline that could win**: retrieval-augmented 5-shot prompting.
- **Statistics for paired comparisons** (McNemar, paired bootstrap) and an explicit list
  of regressions, not just a net accuracy.
- **The judge is calibrated before use**, blind, position-randomised, and from a
  different model family.
- **Fail loudly on GPU memory**: a per-process cap stops Windows from silently spilling
  CUDA memory into system RAM ([docs/02-training.md](docs/02-training.md#26-a-real-problem-when-the-gpu-quietly-runs-out-of-memory)).
- **Ship the adapter**, not a merged model, and serve one base with the adapter toggled per request.

## Limitations

- Test and validation sets are 180 examples each (4-5 per category): good for overall
  accuracy (±~4-6 points at 95%), coarse for per-category claims.
- The categories come from drafters' headings; some clauses honestly fit two of them.
- Balanced sampling means accuracy on the natural distribution of clauses will differ.
- The forgetting check uses subsets of each benchmark (200 items each; 60 IFEval prompts), so
  differences of a few points are within noise.
- vLLM and the GPU containers are configured but were not run on the development machine
  (Windows, no Docker GPU runtime). `hf-serve` was verified; it serves one request at a time.
- Ollama 0.40 no longer accepts LoRA adapters, so the fine-tuned model is not served by
  Ollama here (see docs/04-serving.md for the merge route).
- The 5-epoch sweep run was stopped early to save time; 6 of the 7 planned runs completed.

## Data and licences

LEDGAR is part of [LexGLUE](https://huggingface.co/datasets/coastalcph/lex_glue)
(Tuggener et al., 2020; Chalkidis et al., 2022), CC BY 4.0. The challenge-set clauses in
`data/benchmark/` were written for this project. Llama 3.1 is under the Llama 3.1
Community License.
