"""Command-line entry point: `lora-pipeline <command>` (or `python -m lora_pipeline`).

One command per pipeline stage. Heavy libraries (torch, transformers, lm-eval) are
imported inside the commands that need them, so `lora-pipeline serve` starts in a
small container without a GPU stack installed.

    data        Phase 1  build train/val/test JSONL from raw LEDGAR
    train       Phase 2  one QLoRA training run from a config file
    sweep       Phase 2  several training runs + comparison table + winner
    eval        Phase 3  base vs fine-tuned (and few-shot) on test + challenge sets
    judge       Phase 3  blind pairwise LLM-as-judge (with calibration)
    forgetting  Phase 3  lm-eval-harness general benchmarks, base vs fine-tuned
    export      Phase 4  package the adapter (+ Ollama Modelfile / `ollama create`)
    hf-serve    Phase 4  OpenAI-compatible multi-LoRA server (base + adapter, one copy)
    serve       Phase 4  A/B comparison API + demo page
    bench       Phase 4  latency / throughput / concurrency benchmark
    report      Phase 5  write reports/experiment_report.md from all results
"""

from __future__ import annotations

import os
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
console = Console()

SetOpt = typer.Option(None, "--set", help="Override a config value, e.g. --set lora.r=8 (repeatable)")


@app.command()
def data(config: Path = typer.Option(Path("configs/data.yaml"), help="Data config YAML")) -> None:
    """Phase 1: download, clean, de-duplicate and split the dataset."""
    from lora_pipeline.config import DataConfig, load_config
    from lora_pipeline.data.build import build

    stats = build(load_config(config, DataConfig))
    table = Table(title="dataset funnel")
    table.add_column("stage")
    table.add_column("rows", justify="right")
    for k, v in stats["funnel"].items():
        table.add_row(k, str(v))
    console.print(table)
    console.print({k: v["rows"] for k, v in stats["files"].items()})
    console.print(stats["leakage"])


@app.command()
def train(
    config: Path = typer.Option(Path("configs/train/base.yaml"), help="Training config YAML"),
    set_: list[str] = SetOpt,
) -> None:
    """Phase 2: run one QLoRA fine-tuning job."""
    from lora_pipeline.config import TrainConfig, load_config, parse_overrides
    from lora_pipeline.training.train import train as run_train

    cfg = load_config(config, TrainConfig, parse_overrides(set_))
    metrics = run_train(cfg)
    console.print(metrics)


@app.command()
def sweep(
    config: Path = typer.Option(Path("configs/sweep.yaml"), help="Sweep config YAML"),
    only: list[str] = typer.Option(None, help="Run only these sweep entries (repeatable)"),
    rerun: bool = typer.Option(False, help="Retrain runs that already have metrics.json"),
    summarize_only: bool = typer.Option(False, help="Skip training; rebuild the table from existing runs"),
) -> None:
    """Phase 2: hyperparameter sweep; picks the winner on validation accuracy."""
    from lora_pipeline.config import SweepConfig, load_config
    from lora_pipeline.training.sweep import run_sweep

    result = run_sweep(load_config(config, SweepConfig), only=only, rerun=rerun, summarize_only=summarize_only)
    console.print(f"[bold green]best run:[/] {result['best']['run_name']}  ->  {result['best']['adapter_dir']}")


@app.command(name="eval")
def eval_(
    config: Path = typer.Option(Path("configs/eval.yaml"), help="Eval config YAML"),
    systems: list[str] = typer.Option(None, help="Evaluate only these systems (repeatable)"),
    limit: int = typer.Option(None, help="Use only the first N examples of each dataset"),
    set_: list[str] = SetOpt,
) -> None:
    """Phase 3: score every system on the test split and the challenge benchmark."""
    from lora_pipeline.config import EvalConfig, load_config, parse_overrides
    from lora_pipeline.evaluation.evaluate import run_eval

    summary = run_eval(load_config(config, EvalConfig, parse_overrides(set_)), systems=systems, limit=limit)
    table = Table(title="accuracy (lenient) / macro-F1")
    table.add_column("system")
    for d in next(iter(summary["systems"].values())):
        table.add_column(d, justify="right")
    for name, per_ds in summary["systems"].items():
        table.add_row(name, *[f"{m['accuracy']:.3f} / {m['macro_f1']:.3f}" for m in per_ds.values()])
    console.print(table)


@app.command()
def judge(
    config: Path = typer.Option(Path("configs/eval.yaml"), help="Eval config YAML (judge section)"),
    calibrate_only: bool = typer.Option(False, help="Only measure judge agreement on known answers"),
    skip_calibration: bool = typer.Option(False, help="Do not re-run calibration"),
    limit: int = typer.Option(None, help="Judge at most N examples per dataset"),
    set_: list[str] = SetOpt,
) -> None:
    """Phase 3: blind pairwise LLM-as-judge between two evaluated systems."""
    from lora_pipeline.config import EvalConfig, load_config, parse_overrides
    from lora_pipeline.evaluation.judge import run_judge

    out = run_judge(
        load_config(config, EvalConfig, parse_overrides(set_)),
        calibrate_only=calibrate_only, skip_calibration=skip_calibration, limit=limit,
    )
    console.print(out)


@app.command()
def forgetting(
    config: Path = typer.Option(Path("configs/eval.yaml"), help="Eval config YAML (forgetting section)"),
    set_: list[str] = SetOpt,
) -> None:
    """Phase 3: general-capability benchmarks (lm-eval-harness) before vs after fine-tuning."""
    from lora_pipeline.config import EvalConfig, load_config, parse_overrides
    from lora_pipeline.evaluation.forgetting import run_forgetting

    console.print(run_forgetting(load_config(config, EvalConfig, parse_overrides(set_))))


@app.command()
def export(
    config: Path = typer.Option(Path("configs/deploy.yaml"), help="Deploy config YAML"),
    create_ollama: bool = typer.Option(True, help="Also run `ollama create` with the Modelfile"),
) -> None:
    """Phase 4: package the LoRA adapter for deployment."""
    from lora_pipeline.config import DeployConfig, load_config
    from lora_pipeline.serving.export import create_ollama_model, export_adapter

    cfg = load_config(config, DeployConfig)
    manifest = export_adapter(cfg.export)
    console.print(manifest)
    if create_ollama:
        create_ollama_model(cfg.export)


@app.command()
def serve(
    config: Path = typer.Option(Path("configs/deploy.yaml"), help="Deploy config YAML"),
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
) -> None:
    """Phase 4: start the A/B comparison API (+ demo page at /)."""
    import uvicorn

    os.environ["LORA_PIPELINE_DEPLOY_CONFIG"] = str(config)
    uvicorn.run("lora_pipeline.serving.app:app", host=host, port=port)


@app.command(name="hf-serve")
def hf_serve(
    config: Path = typer.Option(Path("configs/deploy.yaml"), help="Deploy config YAML"),
    host: str = typer.Option(None, help="Override hf_serve.host (use 0.0.0.0 in a container)"),
    port: int = typer.Option(None, help="Override hf_serve.port"),
) -> None:
    """Phase 4: OpenAI-compatible server for the base model + adapter (one copy of the weights)."""
    import uvicorn

    from lora_pipeline.config import DeployConfig, load_config

    os.environ["LORA_PIPELINE_DEPLOY_CONFIG"] = str(config)
    hs = load_config(config, DeployConfig).hf_serve
    uvicorn.run("lora_pipeline.serving.hf_server:app", host=host or hs.host, port=port or hs.port)


@app.command()
def bench(
    config: Path = typer.Option(Path("configs/deploy.yaml"), help="Deploy config YAML"),
    set_: list[str] = SetOpt,
) -> None:
    """Phase 4: tokens/sec, latency P50/P95 and max concurrency against the serving endpoint."""
    from lora_pipeline.config import DeployConfig, load_config, parse_overrides
    from lora_pipeline.serving.bench import run_bench

    cfg = load_config(config, DeployConfig, parse_overrides(set_))
    run_bench(cfg.bench)


@app.command()
def report(
    out: Path = typer.Option(Path("reports/experiment_report.md")),
) -> None:
    """Phase 5: assemble the experiment report from every stage's outputs."""
    from lora_pipeline.reporting.report import write_report

    path = write_report(out)
    console.print(f"wrote {path}")


if __name__ == "__main__":
    app()
