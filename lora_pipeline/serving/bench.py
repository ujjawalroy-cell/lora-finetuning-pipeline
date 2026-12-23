"""Phase 4: serving benchmark: latency percentiles, throughput, max concurrency.

Run it with:  lora-pipeline bench --config configs/deploy.yaml
              (the inference server must be running, e.g. Ollama with both models)

For every model x workload x concurrency level we send N requests, at most
`concurrency` in flight at once, and record:
    latency p50 / p95 / p99   seconds from request sent to full response received
    requests per second       completed requests / wall time
    output tokens per second  generated tokens / wall time (aggregate throughput)
    per-request tokens/s      generated tokens / that request's latency (what one user feels)

Two workloads, because they stress different things:
    classify   the real workload: ~350-token prompt, ~5-token answer. Dominated by
               prompt processing ("prefill"); tokens/s is meaningless here, latency is not.
    generate   a 200-token plain-English explanation of the clause. Dominated by
               token-by-token decoding; this is where tokens/s means something.

"Max concurrent requests" is the highest concurrency level whose p95 latency stays
under `p95_slo_s` with zero errors. Ollama serves `OLLAMA_NUM_PARALLEL` requests at
once and queues the rest, so past that level latency grows roughly linearly.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from typing import Any

import httpx
import numpy as np
from rich.console import Console

from lora_pipeline.config import BenchConfig
from lora_pipeline.llm_client import ChatResult, chat
from lora_pipeline.task import Taxonomy, build_messages
from lora_pipeline.utils import now_iso, read_jsonl, write_json

console = Console()

EXPLAIN_SYSTEM = "You are a helpful legal assistant."
EXPLAIN_USER = "Explain the following contract clause in plain English for a non-lawyer, in about 120 words.\n\nClause:\n{clause}"


def percentile(values: list[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 3) if values else None


def summarize(results: list[ChatResult], wall_s: float) -> dict[str, Any]:
    ok = [r for r in results if r.ok]
    lat = [r.latency_s for r in ok]
    out_tokens = sum(r.completion_tokens or 0 for r in ok)
    per_req = [(r.completion_tokens or 0) / r.latency_s for r in ok if r.latency_s > 0]
    return {
        "n": len(results),
        "errors": len(results) - len(ok),
        "p50_s": percentile(lat, 50),
        "p95_s": percentile(lat, 95),
        "p99_s": percentile(lat, 99),
        "mean_s": round(statistics.fmean(lat), 3) if lat else None,
        "requests_per_s": round(len(ok) / wall_s, 3) if wall_s else None,
        "output_tokens_per_s": round(out_tokens / wall_s, 1) if wall_s else None,
        "per_request_tokens_per_s_p50": percentile(per_req, 50),
        "mean_completion_tokens": round(out_tokens / max(len(ok), 1), 1),
        "wall_s": round(wall_s, 2),
    }


def max_concurrency(levels: list[dict[str, Any]], slo_s: float) -> int | None:
    passing = [lv["concurrency"] for lv in levels if lv["errors"] == 0 and lv["p95_s"] is not None and lv["p95_s"] <= slo_s]
    return max(passing) if passing else None


async def _level(client: httpx.AsyncClient, cfg: BenchConfig, model: str, convs: list, max_tokens: int,
                 concurrency: int) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)

    async def one(msgs):
        async with sem:
            return await chat(client, cfg.backend_url, model, msgs, api_key=cfg.api_key,
                              max_tokens=max_tokens, temperature=0.0, retries=0)

    t0 = time.perf_counter()
    results = await asyncio.gather(*(one(m) for m in convs))
    return summarize(list(results), time.perf_counter() - t0)


async def _bench(cfg: BenchConfig) -> dict[str, Any]:
    taxonomy = Taxonomy.load(cfg.taxonomy_path)
    rows = read_jsonl(cfg.sample_file)
    n = cfg.requests_per_level
    picked = [rows[i % len(rows)] for i in range(n)]
    workloads = {
        "classify": ([build_messages(taxonomy, r["input"]) for r in picked], 24),
        "generate": ([[{"role": "system", "content": EXPLAIN_SYSTEM},
                       {"role": "user", "content": EXPLAIN_USER.format(clause=r["input"])}] for r in picked],
                     cfg.generate_max_tokens),
    }
    report: dict[str, Any] = {"created_at": now_iso(), "backend_url": cfg.backend_url, "p95_slo_s": cfg.p95_slo_s,
                              "requests_per_level": n, "results": []}
    async with httpx.AsyncClient(timeout=600) as client:
        for model in cfg.models:
            # Warm-up: the first request loads the model into GPU memory; keep it out of the numbers.
            warm = await chat(client, cfg.backend_url, model, workloads["classify"][0][0], api_key=cfg.api_key, max_tokens=8)
            if not warm.ok:
                console.print(f"[red]{model}: warm-up failed ({warm.error}); skipping[/]")
                continue
            for wl in cfg.workloads:
                convs, max_tokens = workloads[wl]
                levels = []
                for c in cfg.concurrency_levels:
                    stats = await _level(client, cfg, model, convs, max_tokens, c)
                    stats.update({"model": model, "workload": wl, "concurrency": c})
                    levels.append(stats)
                    console.print(f"  {model:<24} {wl:<9} c={c:<3} p50={stats['p50_s']}s p95={stats['p95_s']}s "
                                  f"rps={stats['requests_per_s']} tok/s={stats['output_tokens_per_s']} err={stats['errors']}")
                report["results"].append({"model": model, "workload": wl, "levels": levels,
                                          "max_concurrency_within_slo": max_concurrency(levels, cfg.p95_slo_s)})
    return report


def run_bench(cfg: BenchConfig) -> dict[str, Any]:
    report = asyncio.run(_bench(cfg))
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(cfg.output_dir / "bench.json", report)
    lines = ["| model | workload | concurrency | p50 s | p95 s | req/s | output tok/s | per-request tok/s | errors |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for res in report["results"]:
        for lv in res["levels"]:
            lines.append(f"| {lv['model']} | {lv['workload']} | {lv['concurrency']} | {lv['p50_s']} | {lv['p95_s']} | "
                         f"{lv['requests_per_s']} | {lv['output_tokens_per_s']} | {lv['per_request_tokens_per_s_p50']} | {lv['errors']} |")
    lines.append("")
    for res in report["results"]:
        lines.append(f"- {res['model']} / {res['workload']}: max concurrency with p95 <= {cfg.p95_slo_s}s "
                     f"and no errors = **{res['max_concurrency_within_slo']}**")
    (cfg.output_dir / "bench.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    console.print("\n".join(lines))
    return report
