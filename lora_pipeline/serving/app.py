"""Phase 4: the A/B comparison API: one clause in, base and fine-tuned answers out.

Run it with:  lora-pipeline serve            (then open http://127.0.0.1:8000)

The server holds no model. It forwards each request to an OpenAI-compatible
inference server (Ollama by default, vLLM in production) under two model names: the
base model and the fine-tuned one. Both get the *same* messages, built by
`task.build_messages`, and are called concurrently.

Endpoints:
    GET  /                 demo page (side-by-side comparison)
    GET  /healthz          liveness + which backend/models are configured
    GET  /v1/taxonomy      the categories
    GET  /v1/eval-scores   headline metrics from the offline evaluation report
    GET  /v1/examples      sample clauses for the demo, incl. ones the fine-tune fixed
    POST /v1/classify      {"clause", "variant": "base"|"finetuned"} -> one answer
    POST /v1/compare       {"clause", "gold_label"?} -> both answers + eval scores

Configuration comes from configs/deploy.yaml (`serve:` section). Environment
variables override it, which is how docker-compose points it at the Ollama container:
    AB_BACKEND_URL, AB_API_KEY, AB_BASE_MODEL, AB_FINETUNED_MODEL
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from lora_pipeline.config import DeployConfig, ServeConfig, load_config
from lora_pipeline.llm_client import chat
from lora_pipeline.task import Taxonomy, build_messages, parse_label
from lora_pipeline.utils import read_json, read_jsonl

ENV_OVERRIDES = {
    "AB_BACKEND_URL": "backend_url",
    "AB_API_KEY": "api_key",
    "AB_BASE_MODEL": "base_model",
    "AB_FINETUNED_MODEL": "finetuned_model",
}


def load_serve_config() -> ServeConfig:
    path = Path(os.environ.get("LORA_PIPELINE_DEPLOY_CONFIG", "configs/deploy.yaml"))
    cfg = load_config(path, DeployConfig).serve if path.exists() else ServeConfig()
    updates = {field: os.environ[env] for env, field in ENV_OVERRIDES.items() if os.environ.get(env)}
    return cfg.model_copy(update=updates)


# --------------------------------------------------------------------------- schemas


class ClassifyRequest(BaseModel):
    clause: str = Field(min_length=1, max_length=20_000)
    variant: Literal["base", "finetuned"] = "finetuned"


class CompareRequest(BaseModel):
    clause: str = Field(min_length=1, max_length=20_000)
    gold_label: str | None = Field(default=None, description="optional; marks each answer right/wrong")


class ModelAnswer(BaseModel):
    variant: Literal["base", "finetuned"]
    model: str
    label: str
    family: str
    valid: bool
    strict: bool
    correct: bool | None
    raw_output: str
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    error: str | None = None


class CompareResponse(BaseModel):
    base: ModelAnswer
    finetuned: ModelAnswer
    agree: bool
    eval_scores: dict[str, Any] | None


# --------------------------------------------------------------------------- app


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_serve_config()
    app.state.cfg = cfg
    app.state.taxonomy = Taxonomy.load(cfg.taxonomy_path)
    app.state.client = httpx.AsyncClient(timeout=cfg.timeout_s)
    yield
    await app.state.client.aclose()


app = FastAPI(title="Contract clause classifier: base vs LoRA A/B", version="1.0", lifespan=lifespan)


async def _answer(variant: Literal["base", "finetuned"], clause: str, gold: str | None) -> ModelAnswer:
    cfg: ServeConfig = app.state.cfg
    taxonomy: Taxonomy = app.state.taxonomy
    model = cfg.base_model if variant == "base" else cfg.finetuned_model
    res = await chat(app.state.client, cfg.backend_url, model, build_messages(taxonomy, clause),
                     api_key=cfg.api_key, max_tokens=cfg.max_tokens, temperature=0.0, retries=1)
    parsed = parse_label(res.text, taxonomy)
    return ModelAnswer(
        variant=variant, model=model, label=parsed.label, family=taxonomy.family_of(parsed.label),
        valid=parsed.valid, strict=parsed.strict, correct=(parsed.label == gold) if gold else None,
        raw_output=res.text, latency_s=round(res.latency_s, 3),
        prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens, error=res.error,
    )


def eval_scores() -> dict[str, Any] | None:
    """Headline numbers from the offline evaluation, shown next to every comparison."""
    cfg: ServeConfig = app.state.cfg
    if not Path(cfg.eval_summary).exists():
        return None
    summary = read_json(cfg.eval_summary)
    keep = ("n", "accuracy", "accuracy_ci95", "macro_f1", "strict_accuracy", "valid_rate", "mean_prompt_tokens")
    out: dict[str, Any] = {
        "systems": {s: {ds: {k: m.get(k) for k in keep} for ds, m in per_ds.items()}
                    for s, per_ds in summary.get("systems", {}).items()},
        "comparisons": {
            name: {ds: {k: h.get(k) for k in ("accuracy_a", "accuracy_b", "b_fixed_a", "b_broke_a", "mcnemar_p")}
                   for ds, h in per_ds.items()}
            for name, per_ds in summary.get("comparisons", {}).items()
        },
    }
    judge_path = Path(cfg.eval_summary).parent.parent / "judge" / "summary.json"
    if judge_path.exists():
        out["judge"] = read_json(judge_path).get("datasets")
    return out


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    cfg: ServeConfig = app.state.cfg
    return {"status": "ok", "backend_url": cfg.backend_url,
            "models": {"base": cfg.base_model, "finetuned": cfg.finetuned_model}}


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return resources.files("lora_pipeline.serving").joinpath("static/index.html").read_text(encoding="utf-8")


@app.get("/v1/taxonomy")
async def taxonomy() -> list[dict[str, str]]:
    return [{"name": c.name, "family": c.family, "definition": c.definition} for c in app.state.taxonomy.categories]


@app.get("/v1/eval-scores")
async def get_eval_scores() -> dict[str, Any]:
    scores = eval_scores()
    if scores is None:
        raise HTTPException(404, "no evaluation summary yet; run `lora-pipeline eval`")
    return scores


@app.get("/v1/examples")
async def examples(limit: int = 12) -> list[dict[str, Any]]:
    """Demo clauses: test examples the fine-tune fixed, then challenge-set examples."""
    cfg: ServeConfig = app.state.cfg
    pred_dir = Path(cfg.eval_summary).parent / "predictions"
    out: list[dict[str, Any]] = []
    base_p, ft_p = pred_dir / "base_zero_shot__test.jsonl", pred_dir / "finetuned__test.jsonl"
    if base_p.exists() and ft_p.exists():
        ft = {r["id"]: r for r in read_jsonl(ft_p)}
        for b in read_jsonl(base_p):
            f = ft.get(b["id"])
            if f and f["correct"] and not b["correct"]:
                out.append({"id": b["id"], "source": "test (fine-tune fixed it)", "clause": b["input"], "gold_label": b["label"]})
    challenge = Path("data/benchmark/challenge.jsonl")
    if challenge.exists():
        for r in read_jsonl(challenge):
            out.append({"id": r["id"], "source": f"challenge ({r['challenge_type']})", "clause": r["input"], "gold_label": r["label"]})
    # Interleave the two sources so the first screen shows both kinds.
    fixed = [e for e in out if e["source"].startswith("test")]
    chal = [e for e in out if e["source"].startswith("challenge")]
    mixed = [e for pair in zip(fixed, chal, strict=False) for e in pair] + fixed[len(chal):] + chal[len(fixed):]
    return mixed[:limit]


@app.post("/v1/classify", response_model=ModelAnswer)
async def classify(req: ClassifyRequest) -> ModelAnswer:
    return await _answer(req.variant, req.clause, None)


@app.post("/v1/compare", response_model=CompareResponse)
async def compare(req: CompareRequest) -> CompareResponse:
    gold = req.gold_label
    if gold is not None and gold not in app.state.taxonomy.labels:
        raise HTTPException(422, f"gold_label must be one of the {len(app.state.taxonomy.labels)} categories")
    base, ft = await asyncio.gather(_answer("base", req.clause, gold), _answer("finetuned", req.clause, gold))
    return CompareResponse(base=base, finetuned=ft, agree=base.label == ft.label, eval_scores=eval_scores())
