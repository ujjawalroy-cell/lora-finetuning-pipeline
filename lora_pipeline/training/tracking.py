"""Experiment tracking: MLflow (default, fully local) or Weights & Biases.

Hugging Face's Trainer already knows how to stream its own logs (loss, learning rate,
eval loss, ...) to both tools via `report_to`. What it does not log is the context a
reader needs to trust a result: the full config, the data fingerprints, the hardware,
which checkpoint won, and the task metrics we compute after training. This module
opens the run *before* the Trainer starts (the Trainer then logs into that same run)
and adds those extras.

MLflow keeps everything on disk in ./mlruns, so it needs no account. Browse it with:
    mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
W&B needs `pip install wandb` and `wandb login`; set `tracking.backend: wandb`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from lora_pipeline.config import TrackingConfig


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


class Tracker:
    """No-op tracker; also the interface the real ones implement."""

    report_to: list[str] = ["none"]

    def start(self, run_name: str, params: dict[str, Any], tags: dict[str, str]) -> None: ...
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None: ...
    def log_artifact(self, path: str | Path) -> None: ...
    def end(self, status: str = "FINISHED") -> None: ...

    @property
    def run_url(self) -> str | None:
        return None


class MLflowTracker(Tracker):
    report_to = ["mlflow"]

    def __init__(self, cfg: TrackingConfig):
        import mlflow

        self.mlflow = mlflow
        self.cfg = cfg
        if cfg.mlflow_tracking_uri.startswith("sqlite:///"):
            Path(cfg.mlflow_tracking_uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
        if mlflow.get_experiment_by_name(cfg.experiment) is None:
            mlflow.create_experiment(
                cfg.experiment, artifact_location=Path(cfg.mlflow_artifact_location).resolve().as_uri()
            )
        mlflow.set_experiment(cfg.experiment)
        # The HF callback reads these; pointing them at our run stops it creating a second one.
        os.environ["MLFLOW_TRACKING_URI"] = cfg.mlflow_tracking_uri
        os.environ["MLFLOW_EXPERIMENT_NAME"] = cfg.experiment
        self.run = None

    def start(self, run_name: str, params: dict[str, Any], tags: dict[str, str]) -> None:
        self.run = self.mlflow.start_run(run_name=run_name)
        # Prefix our params with "cfg." so they never collide with the Trainer's own.
        flat = {f"cfg.{k}": (str(v)[:500] if v is not None else "None") for k, v in flatten(params).items()}
        items = list(flat.items())
        for i in range(0, len(items), 90):  # MLflow accepts at most 100 params per batch
            self.mlflow.log_params(dict(items[i : i + 90]))
        self.mlflow.set_tags(tags)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, int | float)}
        self.mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path: str | Path) -> None:
        p = Path(path)
        if p.is_dir():
            self.mlflow.log_artifacts(str(p), artifact_path=p.name)
        elif p.exists():
            self.mlflow.log_artifact(str(p))

    def end(self, status: str = "FINISHED") -> None:
        self.mlflow.end_run(status=status)

    @property
    def run_url(self) -> str | None:
        return f"mlflow run {self.run.info.run_id}" if self.run else None


class WandbTracker(Tracker):
    report_to = ["wandb"]

    def __init__(self, cfg: TrackingConfig):
        import wandb  # optional dependency: pip install -e ".[wandb]"

        self.wandb = wandb
        self.cfg = cfg
        self.run = None

    def start(self, run_name: str, params: dict[str, Any], tags: dict[str, str]) -> None:
        self.run = self.wandb.init(
            project=self.cfg.wandb_project, entity=self.cfg.wandb_entity, name=run_name,
            config=params, tags=[f"{k}={v}" for k, v in tags.items()][:20],
        )

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        # Final metrics go into the run summary so they show up in the runs table.
        self.run.summary.update(metrics)

    def log_artifact(self, path: str | Path) -> None:
        if Path(path).is_file():
            self.wandb.save(str(path), policy="now")

    def end(self, status: str = "FINISHED") -> None:
        self.run.finish(exit_code=0 if status == "FINISHED" else 1)

    @property
    def run_url(self) -> str | None:
        return getattr(self.run, "url", None)


def make_tracker(cfg: TrackingConfig) -> Tracker:
    if cfg.backend == "mlflow":
        return MLflowTracker(cfg)
    if cfg.backend == "wandb":
        return WandbTracker(cfg)
    return Tracker()
