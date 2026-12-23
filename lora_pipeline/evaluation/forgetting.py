"""Phase 3: catastrophic-forgetting check with EleutherAI's lm-evaluation-harness.

Run it with:  lora-pipeline forgetting --config configs/eval.yaml

Fine-tuning on one narrow task can erode what the model could already do. A model
trained only to answer with a category name may, for example, stop following other
instructions. We measure general capability before and after on standard benchmarks:

    arc_easy, hellaswag, winogrande   knowledge and common-sense reasoning (multiple
                                      choice, scored by log-likelihood, no generation)
    ifeval                            instruction following ("answer in exactly three
                                      bullet points", "do not use commas", ...),
                                      generated with the chat template

"Retention" for a task = fine-tuned score / base score. 1.00 means nothing was lost.
The headline reports the average retention across tasks.

Implementation note: the base model is loaded once and wrapped with the adapter. The
base scores are computed inside `model.disable_adapter()`, so both runs share the
exact same quantised weights, as in the main evaluation.
"""

from __future__ import annotations

import gc
from contextlib import nullcontext
from typing import Any

from rich.console import Console

from lora_pipeline.config import EvalConfig, ModelConfig
from lora_pipeline.evaluation.evaluate import resolve_adapter
from lora_pipeline.utils import now_iso, write_json

console = Console()

# The metric we report per task (lm-eval reports several; these are the conventional ones).
PRIMARY_METRIC = {
    "arc_easy": "acc_norm,none",
    "arc_challenge": "acc_norm,none",
    "hellaswag": "acc_norm,none",
    "winogrande": "acc,none",
    "piqa": "acc_norm,none",
    "boolq": "acc,none",
    "commonsense_qa": "acc,none",
    "mmlu": "acc,none",
    "ifeval": "prompt_level_strict_acc,none",
    "gsm8k": "exact_match,strict-match",
}


def fmt(value: float | None, spec: str) -> str:
    """Format a number, or "n/a" when a score is missing (e.g. retention with a base score of 0)."""
    return "n/a" if value is None else format(value, spec)


def _primary(task: str, metrics: dict[str, Any]) -> tuple[str, float | None]:
    key = PRIMARY_METRIC.get(task)
    if key is None or key not in metrics:  # fall back to the first accuracy-like number
        key = next((k for k in metrics if k.startswith(("acc", "exact_match")) and "stderr" not in k), None)
    value = metrics.get(key) if key else None
    return key or "", (float(value) if isinstance(value, int | float) else None)


def run_forgetting(cfg: EvalConfig) -> dict[str, Any]:
    if cfg.forgetting is None:
        raise ValueError("configs/eval.yaml has no `forgetting:` section")
    import torch
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from peft import PeftModel

    from lora_pipeline.training.model_loading import load_base_model, load_tokenizer

    fcfg = cfg.forgetting
    adapter = resolve_adapter(fcfg.adapter, cfg.best_run_file)
    tokenizer = load_tokenizer(fcfg.base_model)
    base, _ = load_base_model(ModelConfig(base_model=fcfg.base_model, load_in_4bit=fcfg.load_in_4bit))
    model = PeftModel.from_pretrained(base, str(adapter))
    model.eval()

    raw: dict[str, dict[str, Any]] = {"base": {}, "finetuned": {}}
    for variant in ("base", "finetuned"):
        lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=fcfg.batch_size)
        for group in fcfg.groups:
            console.print(f"[bold]{variant}[/] {group.name}: {group.tasks} (limit={group.limit})")
            ctx = model.disable_adapter() if variant == "base" else nullcontext()
            with ctx:
                out = simple_evaluate(
                    model=lm,
                    tasks=group.tasks,
                    limit=group.limit,
                    num_fewshot=group.num_fewshot,
                    apply_chat_template=group.apply_chat_template,
                    gen_kwargs={"max_gen_toks": group.max_gen_toks} if group.max_gen_toks else None,
                    log_samples=False,
                    bootstrap_iters=0,
                    random_seed=0, numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234,
                )
            for task in group.tasks:
                raw[variant][task] = {k: v for k, v in out["results"][task].items() if isinstance(v, int | float)}
        del lm
        gc.collect()
        torch.cuda.empty_cache()

    rows, retentions = [], []
    for task in raw["base"]:
        metric, b = _primary(task, raw["base"][task])
        _, f = _primary(task, raw["finetuned"][task])
        retention = (f / b) if (b and f is not None) else None
        if retention is not None:
            retentions.append(retention)
        rows.append({
            "task": task, "metric": metric, "base": b, "finetuned": f,
            "delta": round(f - b, 4) if (b is not None and f is not None) else None,
            "retention": round(retention, 4) if retention is not None else None,
            "significant_drop": bool(b is not None and f is not None and b - f > fcfg.significant_drop),
        })
    summary = {
        "created_at": now_iso(),
        "base_model": fcfg.base_model,
        "adapter": adapter.as_posix(),
        "groups": [g.model_dump() for g in fcfg.groups],
        "tasks": rows,
        "mean_retention": round(sum(retentions) / len(retentions), 4) if retentions else None,
        "significant_drop_threshold": fcfg.significant_drop,
        "raw": raw,
    }
    fcfg.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(fcfg.output_dir / "summary.json", summary)
    lines = ["| task | metric | base | fine-tuned | delta | retention |", "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['task']} | {r['metric']} | {fmt(r['base'], '.4f')} | {fmt(r['finetuned'], '.4f')} | "
                     f"{fmt(r['delta'], '+.4f')} | {fmt(r['retention'], '.3f')} |")
    lines.append(f"\nMean retention: **{fmt(summary['mean_retention'], '.3f')}**")
    (fcfg.output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    console.print("\n".join(lines))
    return {k: v for k, v in summary.items() if k != "raw"}
