# 2. The training pipeline (Phase 2)

```bash
lora-pipeline train --config configs/train/smoke.yaml     # 10 steps, ~2 min: does everything work?
lora-pipeline train --config configs/train/base.yaml      # one full run
lora-pipeline sweep --config configs/sweep.yaml           # the hyperparameter sweep (hours)
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db  # browse runs at http://127.0.0.1:5000
```

Code: `lora_pipeline/training/` (`train.py` is the script; `model_loading.py`,
`tracking.py`, `sweep.py` support it). Read `train.py` top to bottom; it is written to
be read in order.

---

## 2.1 What one training run does

`train()` in `train.py`, step by step:

1. **Seed and record.** `set_seed(42)` seeds Python, NumPy and PyTorch. The fully
   resolved config (YAML plus any `--set` overrides) is written to
   `outputs/runs/<run>/config.yaml`, so `lora-pipeline train --config
   outputs/runs/<run>/config.yaml` repeats the run.
2. **Cap GPU memory** (`gpu_memory_fraction: 0.9`, see 2.6).
3. **Load data** and check every record's `instruction` matches the current prompt.
4. **Measure token lengths.** If any example is longer than `max_length` (1024), stop:
   truncation would cut off the answer, the only part the loss is computed on.
   Our training examples: mean 360 tokens, 95th percentile 474, max 579.
5. **Convert to TRL's prompt/completion format.** `to_prompt_completion()` builds the
   prompt with `task.build_messages`, the same function evaluation and serving use:
   ```python
   {"prompt": [{"role": "system", "content": "..."}, {"role": "user", "content": "Clause:\n..."}],
    "completion": [{"role": "assistant", "content": "Governing Law"}]}
   ```
6. **Load the 4-bit base model** (`model_loading.load_base_model`; see
   [00-concepts.md](00-concepts.md#04-qlora-keep-the-frozen-part-in-4-bits)) and describe the
   adapter with a PEFT `LoraConfig`.
7. **Open the tracking run** before the trainer starts, so the trainer's own logging
   goes into the same MLflow / W&B run (2.4).
8. **Build `SFTTrainer`** with `peft_config=...`. TRL wraps the frozen model with LoRA
   layers (PEFT keeps their weights in fp32) and enables input gradients so gradient
   checkpointing works with frozen weights.
9. **Train**, evaluating validation loss and saving a checkpoint every 30 steps, with
   early stopping (2.5).
10. **Keep the best checkpoint** (`load_best_model_at_end=True`), save it to
    `adapter/`, and write *which* checkpoint won and *why* into `manifest.json`.
11. **Measure task accuracy on validation** by generating answers with the best
    adapter (`evaluation/hf_generate.py`) and scoring them with the same parser as the
    final evaluation. The sweep compares runs on this number.

## 2.2 The LoRA settings and why

`configs/train/base.yaml`:

| setting | value | why |
|---|---|---|
| `r` | 16 | the brief's suggested start; ~6.8M trainable parameters. The sweep tries 8 and 32 |
| `alpha` | 32 | `alpha = 2r` keeps the update's scale (`alpha/r = 2`) constant across ranks |
| `dropout` | 0.05 | light regularisation; 1,437 examples is a small dataset |
| `target_modules` | `[q_proj, v_proj]` | the LoRA paper's baseline: attention query + value projections |
| `bias` | none | biases stay frozen (Llama's linear layers have none anyway) |

## 2.3 The trainer settings and why

`build_sft_config()` maps our config onto TRL's `SFTConfig` (which extends
transformers' `TrainingArguments`):

| setting | value | why |
|---|---|---|
| `learning_rate` | 2e-4 | standard for LoRA (adapters need ~10x a full fine-tune's LR) |
| `lr_scheduler_type` / warmup | cosine, 5% warmup | ramp up gently, then decay to zero by the end |
| batch | 4 per step x 4 accumulation = **16** | batch 8 was only 6% faster and pushed memory past VRAM (2.6) |
| `max_grad_norm` | 0.3 | gradient clipping value from the QLoRA paper |
| `optim` | `paged_adamw_8bit` | 8-bit Adam state, paged to CPU RAM during spikes |
| `bf16` | true | RTX 40/50-series GPUs support bf16; safer than fp16 (no loss scaling) |
| `gradient_checkpointing` | true, `use_reentrant=False` | recompute activations instead of storing them |
| `max_length` | 1024 | longer than any example (checked in step 4) |
| `completion_only_loss` | true | grade only the answer tokens ([00-concepts.md](00-concepts.md#02-what-fine-tuning-does-mechanically)) |
| `packing` | false | packing concatenates examples; simpler and safer without it at this size |
| `eval_steps` / `save_steps` | 30 / 30 | 3 evaluations per epoch; saves must line up with evaluations so the best one can be kept |
| `load_best_model_at_end` | true, `metric_for_best_model="eval_loss"` | end with the best checkpoint, not the last |

One epoch is 1,437 / 16 = 90 optimizer steps. On the RTX 5060 Ti a step takes ~9.5
seconds; the first full run trained one epoch in 15.6 minutes (555 training tokens/s
including the evaluation pauses) with 8.2 GB peak allocated GPU memory.

## 2.4 Experiment tracking

`tracking.py` supports MLflow (default, local, no account) and Weights & Biases
(`tracking.backend: wandb`, needs `pip install -e ".[wandb]"` and `wandb login`).

**What gets logged, and by whom:**

| logged | by | where to find it |
|---|---|---|
| every hyperparameter (our full config, prefixed `cfg.`) | `tracker.start()` | MLflow run > Parameters |
| the trainer's own arguments (`learning_rate`, `warmup_steps`, ...) | HF's `MLflowCallback` | Parameters |
| training loss, LR, grad norm every 5 steps; validation loss every 30 steps | HF's `MLflowCallback` | Metrics (plot `loss`, `eval_loss` vs step) |
| GPU memory (allocated / reserved / peak) on every log line | `TrackedSFTTrainer.log()` | Metrics `gpu_mem_*` |
| training duration, peak GPU memory, trainable parameters, `best_eval_loss` | `train()` at the end | Metrics (named so they never collide with the trainer's own `eval_loss` / `train_loss` curves) |
| validation accuracy / macro-F1 / valid-output rate | `train()` at the end | Metrics `val_*` |
| config, manifest (environment, data SHA-256s, best checkpoint), log history, validation predictions, the adapter | `tracker.log_artifact()` | Artifacts |

Why override `log()` instead of adding a callback for GPU memory? The MLflow and W&B
integrations are themselves callbacks that receive the log dict. Callbacks we add run
*after* the built-in ones, so values we inserted would never reach the tracker.
Wrapping `Trainer.log` puts them in the dict before anyone reads it.

Everything is also written to plain files in the run directory, so the report and
the sweep table do not depend on the tracker being up.

## 2.5 Early stopping and checkpointing

- Every 30 steps: compute validation loss (completion tokens only) and save a checkpoint.
- `EarlyStoppingCallback(patience=3)`: if validation loss has not improved for 3
  evaluations in a row (one epoch), stop.
- `save_total_limit: 2` keeps disk use bounded. The Trainer never deletes the current
  best checkpoint.
- At the end the best checkpoint is reloaded, saved to `adapter/`, and recorded:

```json
"best_checkpoint": {"checkpoint": "outputs\\runs\\r16-lr2e-4-ep1\\checkpoints\\checkpoint-60",
                    "step": 60, "eval_loss": 0.10032, "global_step": 90, "max_steps": 90,
                    "epochs_completed": 1.0, "stopped_early": false, "n_evaluations": 3,
                    "reason": "lowest validation loss (completion tokens only) across 3 evaluations every 30 steps; early stopping patience = 3 evaluations"}
```

That is the real record from the first sweep run (`outputs/runs/r16-lr2e-4-ep1/manifest.json`).
Validation loss went 0.1248 (step 30) -> **0.1003** (step 60) -> 0.1020 (step 90), so even
in a single epoch the kept adapter is the step-60 one, not the last.

Validation loss chooses the *checkpoint* inside a run. Across runs, the sweep compares
**validation accuracy** from actual generation, because accuracy is what the task is
judged on, and loss and accuracy can disagree: a run can get more confident on the
answers it already had right (loss down) without fixing any new ones (accuracy flat).

## 2.6 A real problem: when the GPU quietly runs out of memory

The first sweep attempt slowed from **9 s/step to 56 s/step** right after the first
evaluation. Nothing crashed. The log showed why:

```
'gpu_mem_reserved_gb': '12.88'   ... training steps
'gpu_mem_reserved_gb': '20.49'   ... after the first evaluation + checkpoint save
```

20.5 GB reserved on a 16 GB card. On Windows the NVIDIA driver (in WDDM mode) lets CUDA
allocations spill into shared system RAM instead of failing, and Task Manager showed
6.1 GB of "shared GPU memory" in use. PyTorch's caching allocator had kept the blocks
it used for evaluation batches (different shapes from training batches) and kept
asking for more. Every step then paid for PCIe traffic to system RAM.

Three changes fixed it (all in `train.py` / `base.yaml`):

1. `torch.cuda.set_per_process_memory_fraction(0.9)`: PyTorch may not reserve more
   than 90% of VRAM. When it hits the cap it frees cached blocks and retries; if that
   is not enough it raises an out-of-memory error. A loud failure beats a silent 6x
   slowdown.
2. `ReleaseCachedMemory` callback: `torch.cuda.empty_cache()` after every evaluation
   and save, so evaluation-shaped blocks go back to the driver.
3. `per_device_eval_batch_size: 4` (was 8).

After the fix, reserved memory stays at ~11-13 GB for the whole run. The lesson for
your own runs: **log reserved memory, not just allocated memory**, and watch step time
after the first evaluation. You can also set the driver's "CUDA - Sysmem Fallback
Policy" to "Prefer No Sysmem Fallback" in the NVIDIA Control Panel, which turns the
slowdown into an immediate error. That is a system setting, so the pipeline does not
change it for you.

## 2.7 The hyperparameter sweep

`configs/sweep.yaml` varies **one factor at a time** around the baseline, so each
difference in the results table has one cause:

| run | rank | alpha | learning rate | epochs |
|---|---:|---:|---:|---:|
| r16-lr2e-4-ep1 (baseline) | 16 | 32 | 2e-4 | 1 |
| r8-lr2e-4-ep1 | **8** | 16 | 2e-4 | 1 |
| r32-lr2e-4-ep1 | **32** | 64 | 2e-4 | 1 |
| r16-lr1e-4-ep1 | 16 | 32 | **1e-4** | 1 |
| r16-lr5e-4-ep1 | 16 | 32 | **5e-4** | 1 |
| r16-lr2e-4-ep3 | 16 | 32 | 2e-4 | **3** |
| r16-lr2e-4-ep5 | 16 | 32 | 2e-4 | **5** |

That covers the brief's grid of rank (8, 16, 32), learning rate (1e-4, 2e-4, 5e-4) and
epochs (1, 3, 5) in 7 runs instead of 27. Rank and learning rate are compared at 1
epoch, a cheap proxy (~17 minutes a run on this GPU); the epoch runs show whether
longer training helps or overfits, with early stopping allowed to end them sooner.

How `sweep.py` runs it:

- Each run is a **separate process** (`python -m lora_pipeline train --set ...`). When
  it exits, the operating system returns all of its GPU memory, and a crash in one run
  does not kill the rest.
- Runs that already have `metrics.json` are **skipped**, so an interrupted sweep resumes
  where it stopped (`--rerun` forces retraining; `--only NAME` runs one entry).
- The winner has the highest **validation** accuracy (ties broken by lower validation
  loss) and is written to `outputs/best_run.json`. The evaluation reads that file; the
  test split plays no part in the choice.
- Results go to `reports/sweep/sweep_results.{md,csv,json}`.

**Reading the table honestly.** The validation set has 180 examples, so one example is
0.56 percentage points, and a 95% interval on an accuracy around 90% is roughly ±4
points. Two runs 1-2 points apart are not meaningfully different; the report's figure
draws each run's bootstrap interval to make that visible. Choosing the top run is
still the right procedure, but do not tell a story about a 1-point gap.

The sweep results and the selected configuration are in
[05-results.md](05-results.md) and `reports/experiment_report.md`.

## 2.8 Reproducibility checklist

Each run directory contains everything needed to explain or repeat it:

- `config.yaml`: the resolved config. Rerun with `--config` on it.
- `manifest.json`: Python/library versions, GPU, CUDA, git commit (when in a git
  repo), SHA-256 of the train and validation files, how the model was loaded
  (quantisation settings), token statistics, the best-checkpoint record.
- `requirements-lock.txt` (repo root): exact versions of every package.

What is *not* bit-for-bit reproducible: GPU kernels for some operations are
non-deterministic, so a rerun gives slightly different losses (in the 3rd-4th decimal)
and occasionally flips a borderline validation example. That is normal; the seeds make
data order and initialisation identical.

Next: [03-evaluation.md](03-evaluation.md).
