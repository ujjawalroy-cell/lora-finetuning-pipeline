"""Phase 3: evaluate every system on every dataset, then compare them head-to-head.

Run it with:  lora-pipeline eval --config configs/eval.yaml

A *system* is a model plus a prompting strategy (see configs/eval.yaml):
    base_zero_shot   base Llama 3.1 8B, the training prompt          <- the baseline
    base_knn_5shot   base model + 5 retrieved solved examples        <- the RAG baseline
    finetuned        base model + LoRA adapter, the training prompt  <- the candidate

Every system answers every example of every dataset (the 10% test split and the
handcrafted challenge set) with greedy decoding and the same parser, so the only
thing that differs between `base_zero_shot` and `finetuned` is the adapter.

Two backends produce the outputs:
    hf      the base model is loaded once in 4-bit; the adapter is switched on for
            `finetuned` and off (`disable_adapter()`) for the base systems. Same
            weights, same quantisation, same code path: the cleanest comparison.
    openai  any OpenAI-compatible server (Ollama, vLLM). Use it to check that the
            *deployed* model still scores what the offline evaluation says.

Outputs (reports/eval/ by default):
    predictions/<system>__<dataset>.jsonl   one scored row per example
    summary.json                            metrics for every system x dataset + comparisons
    comparison_<a>__vs__<b>.md              readable head-to-head with helped / hurt examples
"""

from __future__ import annotations

import asyncio
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from rich.console import Console

from lora_pipeline.config import EvalConfig, HFBackendConfig, OpenAIBackendConfig, SystemSpec
from lora_pipeline.evaluation.hf_generate import Generation
from lora_pipeline.evaluation.metrics import bootstrap_ci, head_to_head
from lora_pipeline.evaluation.retrieval import KnnRetriever
from lora_pipeline.evaluation.scoring import score
from lora_pipeline.llm_client import chat_many
from lora_pipeline.task import Taxonomy, build_messages
from lora_pipeline.utils import now_iso, read_json, read_jsonl, sha256_file, write_json, write_jsonl

console = Console()


def resolve_adapter(adapter: str | None, best_run_file: Path) -> Path | None:
    """`None` -> base model, "best" -> the sweep winner, anything else -> a path."""
    if adapter is None:
        return None
    if adapter == "best":
        if not best_run_file.exists():
            raise FileNotFoundError(f"{best_run_file} not found; run `lora-pipeline sweep` first")
        return Path(read_json(best_run_file)["adapter_dir"])
    return Path(adapter)


# --------------------------------------------------------------------------- backends


class HFBackend:
    def __init__(self, cfg: HFBackendConfig, adapters: dict[str, Path]):
        import torch

        from lora_pipeline.config import ModelConfig
        from lora_pipeline.training.model_loading import load_base_model, load_tokenizer

        self.cfg = cfg
        if torch.cuda.is_available() and cfg.gpu_memory_fraction < 1.0:
            torch.cuda.set_per_process_memory_fraction(cfg.gpu_memory_fraction)
        self.tokenizer = load_tokenizer(cfg.base_model)
        model, _ = load_base_model(ModelConfig(base_model=cfg.base_model, load_in_4bit=cfg.load_in_4bit,
                                                 compute_dtype=cfg.compute_dtype))
        if adapters:
            from peft import PeftModel

            names = list(adapters)
            model = PeftModel.from_pretrained(model, str(adapters[names[0]]), adapter_name=names[0])
            for name in names[1:]:
                model.load_adapter(str(adapters[name]), adapter_name=name)
        self.model = model

    def generate(self, spec: SystemSpec, conversations: list[list[dict[str, str]]]) -> list[Generation]:
        from lora_pipeline.evaluation.hf_generate import generate

        if spec.adapter is None:
            # Same loaded weights, adapter bypassed: this *is* the base model.
            ctx = self.model.disable_adapter() if hasattr(self.model, "disable_adapter") else nullcontext()
        else:
            self.model.set_adapter(spec.name)
            ctx = nullcontext()
        with ctx:
            return generate(self.model, self.tokenizer, conversations, max_new_tokens=self.cfg.max_new_tokens,
                            batch_size=self.cfg.batch_size, max_batch_tokens=self.cfg.max_batch_tokens)


class OpenAIBackend:
    def __init__(self, cfg: OpenAIBackendConfig):
        self.cfg = cfg

    def generate(self, spec: SystemSpec, conversations: list[list[dict[str, str]]]) -> list[Generation]:
        if not spec.served_model:
            raise ValueError(f"system {spec.name!r} needs `served_model` for the openai backend")
        results = asyncio.run(chat_many(
            self.cfg.base_url, spec.served_model, conversations,
            concurrency=self.cfg.concurrency, timeout_s=self.cfg.timeout_s,
            api_key=self.cfg.api_key, max_tokens=self.cfg.max_tokens, temperature=0.0,
        ))
        errors = sum(not r.ok for r in results)
        if errors:
            console.print(f"[yellow]{errors} requests failed for {spec.name}; scored as wrong[/]")
        return [Generation(r.text, r.prompt_tokens or 0, r.completion_tokens or 0, r.latency_s) for r in results]


# --------------------------------------------------------------------------- harness


def _comparison_markdown(name_a: str, name_b: str, per_ds: dict[str, dict[str, Any]], max_examples: int = 8) -> str:
    lines = [f"# {name_b} vs {name_a}", ""]
    for ds, h in per_ds.items():
        d = h["accuracy_diff"]
        lines += [
            f"## {ds} (n={h['n']})", "",
            f"- accuracy: {h['accuracy_a']:.3f} -> {h['accuracy_b']:.3f} "
            f"(diff {d['diff']:+.3f}, 95% CI [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}])",
            f"- fixed by {name_b}: {h['b_fixed_a']}   broken by {name_b}: {h['b_broke_a']}   "
            f"both right: {h['both_correct']}   both wrong: {h['both_wrong']}",
            f"- McNemar exact p = {h['mcnemar_p']:.4g}", "",
        ]
        for title, key in (("Helped (regressions fixed)", "helped"), ("Hurt (new regressions)", "hurt")):
            lines += [f"### {title}", ""]
            if not h[key]:
                lines += ["_none_", ""]
            for ex in h[key][:max_examples]:
                lines += [f"- `{ex['id']}` gold **{ex['gold']}** | {name_a}: {ex['a_pred']} | "
                          f"{name_b}: {ex['b_pred']}  \n  > {ex['text'][:240]}"]
            lines.append("")
    return "\n".join(lines)


def run_eval(cfg: EvalConfig, systems: list[str] | None = None, limit: int | None = None) -> dict[str, Any]:
    taxonomy = Taxonomy.load(cfg.taxonomy_path)
    specs = [s for s in cfg.systems if not systems or s.name in systems]
    datasets = {name: read_jsonl(path)[:limit] if limit else read_jsonl(path) for name, path in cfg.datasets.items()}
    adapters = {s.name: resolve_adapter(s.adapter, cfg.best_run_file) for s in specs}
    adapters = {k: v for k, v in adapters.items() if v is not None}

    retriever = None
    if any(s.prompt == "knn_few_shot" for s in specs):
        retriever = KnnRetriever(read_jsonl(cfg.train_file))

    console.print(f"[bold]backend[/] {cfg.backend}; systems {[s.name for s in specs]}; "
                  f"datasets { {k: len(v) for k, v in datasets.items()} }")
    backend = HFBackend(cfg.hf, adapters) if cfg.backend == "hf" else OpenAIBackend(cfg.openai)

    out_dir = cfg.output_dir
    summary_path = out_dir / "summary.json"
    # Merge with an earlier run so evaluating one extra system keeps the others' results.
    summary: dict[str, Any] = read_json(summary_path) if summary_path.exists() else {}
    summary.update({"created_at": now_iso(), "backend": cfg.backend,
                    "base_model": cfg.hf.base_model if cfg.backend == "hf" else cfg.openai.base_url})
    summary.setdefault("systems", {})
    summary.setdefault("system_specs", {})
    summary["datasets"] = {
        name: {"path": Path(p).as_posix(), "n": len(datasets[name]), "sha256": sha256_file(p)}
        for name, p in cfg.datasets.items()
    }

    preds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for spec in specs:
        preds[spec.name] = {}
        summary["systems"].setdefault(spec.name, {})
        summary["system_specs"][spec.name] = {
            **spec.model_dump(),
            "adapter_path": adapters[spec.name].as_posix() if spec.name in adapters else None,
        }
        for ds_name, rows in datasets.items():
            convs = [
                build_messages(taxonomy, r["input"],
                               retriever.demos(r["input"], spec.k) if spec.prompt == "knn_few_shot" else ())
                for r in rows
            ]
            t0 = time.perf_counter()
            gens = backend.generate(spec, convs)
            seconds = time.perf_counter() - t0
            extras = [{"prompt_tokens": g.prompt_tokens, "completion_tokens": g.completion_tokens,
                       "latency_s": round(g.latency_s, 4)} for g in gens]
            rows_out, metrics = score(rows, [g.text for g in gens], taxonomy, extras)
            metrics["accuracy_ci95"] = bootstrap_ci([r["correct"] for r in rows_out], cfg.bootstrap_samples, cfg.seed)
            metrics["mean_prompt_tokens"] = round(sum(g.prompt_tokens for g in gens) / max(len(gens), 1), 1)
            metrics["seconds"] = round(seconds, 1)
            write_jsonl(out_dir / "predictions" / f"{spec.name}__{ds_name}.jsonl", rows_out)
            preds[spec.name][ds_name] = rows_out
            summary["systems"][spec.name][ds_name] = metrics
            console.print(f"  {spec.name:<16} {ds_name:<10} acc={metrics['accuracy']:.3f} "
                          f"macro_f1={metrics['macro_f1']:.3f} valid={metrics['valid_rate']:.3f} ({seconds:.0f}s)")

    # Head-to-head comparisons need both systems' predictions; load from disk if needed.
    summary.setdefault("comparisons", {})
    for a, b in cfg.comparisons:
        per_ds = {}
        for ds_name in datasets:
            rows_ab = []
            for sys_name in (a, b):
                p = preds.get(sys_name, {}).get(ds_name)
                path = out_dir / "predictions" / f"{sys_name}__{ds_name}.jsonl"
                if p is None and path.exists():
                    p = read_jsonl(path)
                rows_ab.append(p)
            if rows_ab[0] is None or rows_ab[1] is None:
                continue
            per_ds[ds_name] = head_to_head(rows_ab[0], rows_ab[1], cfg.bootstrap_samples, cfg.seed)
        if per_ds:
            key = f"{a}__vs__{b}"
            (out_dir / f"comparison_{key}.md").write_text(_comparison_markdown(a, b, per_ds), encoding="utf-8")
            write_json(out_dir / f"comparison_{key}.json", per_ds)
            summary["comparisons"][key] = {
                ds: {k: v for k, v in h.items() if k not in ("helped", "hurt")} for ds, h in per_ds.items()
            }
    write_json(summary_path, summary)
    return summary
