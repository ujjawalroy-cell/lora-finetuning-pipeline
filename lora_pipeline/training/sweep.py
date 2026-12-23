"""Phase 2: hyperparameter sweep.

Run it with:  lora-pipeline sweep --config configs/sweep.yaml

A sweep is a list of named runs, each one the base training config plus a few
overrides. We vary one factor at a time around the baseline (rank, then learning
rate, then epochs), so that each difference in the table has a single cause.

Design decisions worth knowing:
- Every run is a separate `lora-pipeline train` *process*. When it exits, all GPU
  memory is returned, and a crash in one run does not kill the others.
- Finished runs are skipped on the next invocation (pass --rerun to retrain), so an
  interrupted sweep resumes where it stopped.
- The winner is chosen on validation accuracy (ties broken by validation loss).
  The test split is never looked at here; it is reserved for the final evaluation.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import pandas as pd
from rich.console import Console

from lora_pipeline.config import SweepConfig, TrainConfig, load_config
from lora_pipeline.utils import now_iso, read_json, write_json

console = Console()

COLUMNS = [
    "run_name", "lora_r", "lora_alpha", "learning_rate", "num_train_epochs", "target_modules",
    "epochs_completed", "best_step", "stopped_early", "eval_loss", "val_accuracy",
    "val_macro_f1", "val_valid_rate", "train_minutes", "peak_gpu_mem_gb", "trainable_params",
]


def _override_args(overrides: dict[str, Any]) -> list[str]:
    args = []
    for key, value in overrides.items():
        if isinstance(value, list):
            value = "[" + ", ".join(map(str, value)) + "]"
        args += ["--set", f"{key}={value}"]
    return args


def run_sweep(
    cfg: SweepConfig, only: list[str] | None = None, rerun: bool = False, summarize_only: bool = False
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for run in cfg.runs:
        if only and run.name not in only:
            continue
        overrides = {"run_name": run.name, **run.overrides}
        train_cfg = load_config(cfg.base_config, TrainConfig, overrides)  # validates before launching
        metrics_path = train_cfg.run_dir / "metrics.json"
        if not summarize_only and (rerun or not metrics_path.exists()):
            console.rule(f"[bold]sweep run {run.name}[/]  overrides={run.overrides}")
            cmd = [sys.executable, "-m", "lora_pipeline", "train", "--config", str(cfg.base_config),
                   *_override_args(overrides)]
            code = subprocess.run(cmd).returncode
            if code != 0:
                console.print(f"[red]run {run.name} failed with exit code {code}; continuing[/]")
                continue
        if metrics_path.exists():
            m = read_json(metrics_path)
            m["train_minutes"] = round(m["train_seconds"] / 60, 1)
            m["adapter_dir"] = (train_cfg.run_dir / "adapter").as_posix()
            results.append(m)

    if not results:
        raise RuntimeError("no finished runs to summarise")

    metric, tie = cfg.selection_metric, cfg.tie_breaker
    best = max(results, key=lambda m: (m.get(metric, float("-inf")), -(m.get(tie) or 0.0)))

    df = pd.DataFrame(results)[[c for c in COLUMNS if c in results[0]]]
    df = df.sort_values(metric, ascending=False)
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.results_dir / "sweep_results.csv", index=False)
    (cfg.results_dir / "sweep_results.md").write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")
    write_json(cfg.results_dir / "sweep_results.json", results)

    best_run = {
        "run_name": best["run_name"],
        "adapter_dir": best["adapter_dir"],
        "selection_metric": metric,
        "value": best.get(metric),
        "tie_breaker": tie,
        "selected_at": now_iso(),
        "candidates": len(results),
        "reason": f"highest {metric} on the validation split among {len(results)} sweep runs "
        f"(ties broken by lower {tie}); the test split was not used",
    }
    write_json("outputs/best_run.json", best_run)
    console.print(df.to_string(index=False))
    return {"results": results, "best": best_run}
