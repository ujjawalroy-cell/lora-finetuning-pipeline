"""Phase 2: QLoRA fine-tuning with tracking, checkpointing and early stopping.

Run it with:
    lora-pipeline train --config configs/train/base.yaml
    lora-pipeline train --config configs/train/base.yaml --set lora.r=32 --set run_name=r32

What happens, in order:
 1. Seed every random number generator and write the resolved config into the run dir.
 2. Load the data and convert each record into TRL's conversational prompt/completion
    format. The prompt is built by `task.build_messages`, the same function used at
    evaluation and serving time.
 3. Load the 4-bit base model, and describe the LoRA adapter to attach (LoraConfig).
 4. Let TRL's SFTTrainer wrap the model with the adapter and train it. Because the
    data is prompt/completion, the loss is computed on the completion tokens only
    (the category name plus the end-of-turn token), not on the long system prompt.
 5. Every `eval_steps` optimizer steps: compute validation loss, save a checkpoint,
    and let EarlyStoppingCallback stop the run once validation loss has not improved
    for `early_stopping_patience` evaluations in a row.
 6. Reload the best checkpoint (`load_best_model_at_end`), save it as `adapter/`,
    and record which checkpoint won and why.
 7. Generate answers for the validation set and compute task accuracy. The sweep
    picks its winner on this number, not on loss.

Outputs (outputs/runs/<run_name>/):
    config.yaml           resolved config: rerun with `--config` on this file
    adapter/              the LoRA weights + adapter_config.json (tens of MB)
    checkpoints/          intermediate checkpoints (best + latest are kept)
    log_history.json      every logged loss/lr/eval value, for plotting curves
    val_predictions.jsonl validation outputs from the best checkpoint
    metrics.json          final numbers (also logged to MLflow / W&B)
    manifest.json         environment, data hashes, timings, best checkpoint
"""

from __future__ import annotations

import re
import time
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig
from rich.console import Console
from transformers import EarlyStoppingCallback, TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer

from lora_pipeline.config import TrainConfig, dump_config
from lora_pipeline.evaluation.hf_generate import generate
from lora_pipeline.evaluation.scoring import score
from lora_pipeline.task import Taxonomy, build_messages, build_system_prompt
from lora_pipeline.training.model_loading import load_base_model, load_tokenizer
from lora_pipeline.training.tracking import make_tracker
from lora_pipeline.utils import (
    environment_snapshot,
    now_iso,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)

console = Console()


class ReleaseCachedMemory(TrainerCallback):
    """Return PyTorch's cached GPU blocks to the driver after each evaluation and save.

    Evaluation batches have different shapes from training batches. Without this, the
    caching allocator keeps both sets of blocks reserved, and on a 16 GB card that was
    enough to push reserved memory past physical VRAM (see gpu_memory_fraction).
    """

    def on_evaluate(self, args, state, control, **kwargs):
        torch.cuda.empty_cache()

    def on_save(self, args, state, control, **kwargs):
        torch.cuda.empty_cache()


class TrackedSFTTrainer(SFTTrainer):
    """SFTTrainer that adds GPU memory readings to every log line.

    Overriding `log` (rather than adding a callback) matters: the MLflow / W&B
    integrations are themselves callbacks that read the same log dict, and a callback
    we add would run after them, too late for its values to be reported.
    """

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        if torch.cuda.is_available():
            gb = 1024**3
            logs = {
                **logs,
                "gpu_mem_allocated_gb": round(torch.cuda.memory_allocated() / gb, 3),
                "gpu_mem_reserved_gb": round(torch.cuda.memory_reserved() / gb, 3),
                "gpu_mem_peak_gb": round(torch.cuda.max_memory_allocated() / gb, 3),
            }
        super().log(logs, start_time)


def to_prompt_completion(row: dict[str, Any], taxonomy: Taxonomy) -> dict[str, Any]:
    return {
        "prompt": build_messages(taxonomy, row["input"]),
        "completion": [{"role": "assistant", "content": row["output"]}],
    }


def token_stats(rows: list[dict[str, Any]], taxonomy: Taxonomy, tokenizer) -> dict[str, float]:
    lengths = []
    for r in rows:
        ex = to_prompt_completion(r, taxonomy)
        ids = tokenizer.apply_chat_template(ex["prompt"] + ex["completion"], tokenize=True)
        if isinstance(ids, dict) or hasattr(ids, "keys"):  # some tokenizers return a BatchEncoding
            ids = ids["input_ids"]
        lengths.append(len(ids))
    lengths.sort()
    return {
        "mean": round(sum(lengths) / len(lengths), 1),
        "p95": lengths[int(0.95 * (len(lengths) - 1))],
        "max": lengths[-1],
        "total": sum(lengths),
    }


def _step_of(checkpoint: str | None) -> int | None:
    m = re.search(r"checkpoint-(\d+)", checkpoint or "")
    return int(m.group(1)) if m else None


def build_sft_config(cfg: TrainConfig, report_to: list[str]) -> SFTConfig:
    t = cfg.training
    return SFTConfig(
        output_dir=str(cfg.run_dir / "checkpoints"),
        run_name=cfg.run_name,
        seed=cfg.seed,
        data_seed=cfg.seed,
        # --- optimisation
        num_train_epochs=t.num_train_epochs,
        max_steps=t.max_steps,
        learning_rate=t.learning_rate,
        lr_scheduler_type=t.lr_scheduler_type,
        warmup_steps=t.warmup_ratio,  # a float in [0, 1) is read as a fraction of total steps
        per_device_train_batch_size=t.per_device_train_batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        per_device_eval_batch_size=t.per_device_eval_batch_size,
        weight_decay=t.weight_decay,
        max_grad_norm=t.max_grad_norm,
        optim=t.optim,
        bf16=cfg.model.compute_dtype == "bfloat16",
        fp16=cfg.model.compute_dtype == "float16",
        gradient_checkpointing=cfg.model.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # --- data
        max_length=t.max_length,
        completion_only_loss=True,  # loss on the answer tokens only
        packing=False,
        # --- evaluation, checkpointing, early stopping
        eval_strategy="steps",
        eval_steps=t.eval_steps,
        save_strategy="steps",
        save_steps=t.save_steps,
        save_total_limit=t.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        # --- logging
        logging_steps=t.logging_steps,
        logging_first_step=True,
        report_to=report_to,
        dataloader_num_workers=0,  # worker processes are slow to start on Windows
    )


def train(cfg: TrainConfig) -> dict[str, Any]:
    set_seed(cfg.seed)
    if torch.cuda.is_available() and cfg.training.gpu_memory_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(cfg.training.gpu_memory_fraction)
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, run_dir / "config.yaml")
    taxonomy = Taxonomy.load(cfg.taxonomy_path)

    # ---- data
    train_rows = read_jsonl(cfg.train_file)
    val_rows = read_jsonl(cfg.val_file)
    if cfg.training.max_train_samples:
        train_rows = train_rows[: cfg.training.max_train_samples]
    if cfg.training.max_eval_samples:
        val_rows = val_rows[: cfg.training.max_eval_samples]
    expected = build_system_prompt(taxonomy)
    stale = sum(r["instruction"] != expected for r in train_rows + val_rows)
    if stale:
        raise ValueError(
            f"{stale} records were built with a different taxonomy/prompt; rerun `lora-pipeline data`"
        )

    tokenizer = load_tokenizer(cfg.model.base_model)
    stats = token_stats(train_rows, taxonomy, tokenizer)
    if stats["max"] > cfg.training.max_length:
        # Truncation would cut off the answer, the only part the loss looks at.
        raise ValueError(f"longest example is {stats['max']} tokens > max_length {cfg.training.max_length}")
    console.print(f"[bold]train[/] {len(train_rows)} examples, tokens/example {stats}")

    train_ds = Dataset.from_list([to_prompt_completion(r, taxonomy) for r in train_rows])
    val_ds = Dataset.from_list([to_prompt_completion(r, taxonomy) for r in val_rows])

    # ---- model + adapter definition
    model, load_info = load_base_model(cfg.model)
    lora = cfg.lora
    peft_config = LoraConfig(
        r=lora.r,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        target_modules=lora.target_modules,
        bias=lora.bias,
        task_type="CAUSAL_LM",
    )

    # ---- tracking
    tracker = make_tracker(cfg.tracking)
    data_fingerprint = {
        "train_sha256": sha256_file(cfg.train_file),
        "val_sha256": sha256_file(cfg.val_file),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
    }
    env = environment_snapshot()
    tracker.start(
        cfg.run_name,
        params={**cfg.model_dump(mode="json"), "data": data_fingerprint, "tokens": stats},
        tags={"base_model": cfg.model.base_model, "task": "ledgar-clause-classification",
              "gpu": str(env.get("gpu")), "git_commit": str(env.get("git_commit"))},
    )

    trainer = TrackedSFTTrainer(
        model=model,
        args=build_sft_config(cfg, tracker.report_to),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=cfg.training.early_stopping_patience,
                early_stopping_threshold=cfg.training.early_stopping_threshold,
            ),
            ReleaseCachedMemory(),
        ],
    )
    trainable, total = trainer.model.get_nb_trainable_parameters()
    console.print(
        f"[bold]LoRA[/] r={lora.r} alpha={lora.alpha} on {lora.target_modules}: "
        f"{trainable:,} trainable of {total:,} parameters ({100 * trainable / total:.3f}%)"
    )

    # ---- train
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    status = "FAILED"
    try:
        train_result = trainer.train()
        status = "FINISHED"
    finally:
        if status == "FAILED":
            tracker.end(status)
    train_seconds = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0

    state = trainer.state
    n_evals = sum(1 for e in state.log_history if "eval_loss" in e)
    best = {
        "checkpoint": state.best_model_checkpoint,
        "step": _step_of(state.best_model_checkpoint),
        "eval_loss": state.best_metric,
        "global_step": state.global_step,
        "max_steps": state.max_steps,
        "epochs_completed": round(state.epoch or 0.0, 3),
        "stopped_early": state.global_step < state.max_steps,
        "n_evaluations": n_evals,
        "reason": (
            f"lowest validation loss (completion tokens only) across {n_evals} evaluations "
            f"every {cfg.training.eval_steps} steps; early stopping patience = "
            f"{cfg.training.early_stopping_patience} evaluations"
        ),
    }
    console.print(f"[bold green]best checkpoint[/] {best}")

    # load_best_model_at_end=True means trainer.model now holds the best weights.
    adapter_dir = run_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    write_json(run_dir / "log_history.json", state.log_history)

    # ---- task metric on validation (what the sweep compares)
    metrics: dict[str, Any] = {
        "run_name": cfg.run_name,
        "train_loss": round(float(train_result.training_loss), 5),
        "eval_loss": round(float(state.best_metric), 5) if state.best_metric is not None else None,
        "best_step": best["step"],
        "global_step": state.global_step,
        "epochs_completed": best["epochs_completed"],
        "stopped_early": best["stopped_early"],
        "train_seconds": round(train_seconds, 1),
        "peak_gpu_mem_gb": round(peak_gb, 2),
        "trainable_params": trainable,
        "trainable_pct": round(100 * trainable / total, 4),
        "tokens_per_example_mean": stats["mean"],
        "train_tokens_per_second": round(stats["total"] * best["epochs_completed"] / max(train_seconds, 1e-9), 1),
        "lora_r": lora.r,
        "lora_alpha": lora.alpha,
        "learning_rate": cfg.training.learning_rate,
        "num_train_epochs": cfg.training.num_train_epochs,
        "target_modules": ",".join(lora.target_modules),
    }
    if cfg.post_train_eval.enabled:
        pe = cfg.post_train_eval
        rows = val_rows[: pe.max_samples] if pe.max_samples else val_rows
        convs = [build_messages(taxonomy, r["input"]) for r in rows]
        t1 = time.perf_counter()
        gens = generate(trainer.model, tokenizer, convs, max_new_tokens=pe.max_new_tokens, batch_size=pe.batch_size)
        preds, val_metrics = score(rows, [g.text for g in gens], taxonomy)
        write_jsonl(run_dir / "val_predictions.jsonl", preds)
        metrics.update({
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_strict_accuracy": val_metrics["strict_accuracy"],
            "val_valid_rate": val_metrics["valid_rate"],
            "val_generation_seconds": round(time.perf_counter() - t1, 1),
        })
        console.print(
            f"[bold]validation[/] accuracy={val_metrics['accuracy']:.3f} "
            f"macro_f1={val_metrics['macro_f1']:.3f} valid={val_metrics['valid_rate']:.3f}"
        )

    manifest = {
        "run_name": cfg.run_name,
        "finished_at": now_iso(),
        "environment": env,
        "model_loading": load_info,
        "data": data_fingerprint,
        "tokens": stats,
        "best_checkpoint": best,
        "tracking": {"backend": cfg.tracking.backend, "run": tracker.run_url},
        "adapter_dir": adapter_dir.as_posix(),
    }
    write_json(run_dir / "metrics.json", metrics)
    write_json(run_dir / "manifest.json", manifest)
    summary = {k: v for k, v in metrics.items() if isinstance(v, int | float) and not isinstance(v, bool)}
    # The trainer already logs time series called "eval_loss" and "train_loss". Logging the
    # end-of-run summary under the same names would add a stray point at step 0 to those
    # curves, so the best validation loss gets its own name.
    summary["best_eval_loss"] = summary.pop("eval_loss", None)
    summary.pop("train_loss", None)
    tracker.log_metrics({k: v for k, v in summary.items() if v is not None})
    for p in ("config.yaml", "metrics.json", "manifest.json", "log_history.json", "val_predictions.jsonl"):
        tracker.log_artifact(run_dir / p)
    tracker.log_artifact(adapter_dir)
    tracker.end("FINISHED")
    return metrics

