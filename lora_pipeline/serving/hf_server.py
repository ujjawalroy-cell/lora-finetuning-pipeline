"""A minimal OpenAI-compatible multi-LoRA server: one base model, adapters per request.

Run it with:  lora-pipeline hf-serve --config configs/deploy.yaml      (port 8001)

Why this exists. The original deployment plan attached the adapter in Ollama with a
Modelfile `ADAPTER` line. Ollama 0.40 (the version on the development machine) answers
`ollama create` with "LoRA adapters are no longer supported". The remaining Ollama
route is to merge the adapter into full-precision weights and import the merged model
(see docs/04-serving.md). This server is the other route, and the one vLLM takes in
production: load the 4-bit base **once**, and pick the adapter per request by model name.

    "model": "ledgar-clause"  -> base + LoRA adapter
    "model": "ledgar-base"    -> the same weights with the adapter switched off

Because it serves the exact weights, quantisation and chat template the offline
evaluation used, deployed answers match the evaluated ones; there is no Q4_K_M vs NF4
or chat-template skew to worry about.

What it does not do: batch concurrent requests. Requests are served one at a time
(an asyncio lock around `generate`), so throughput does not grow with concurrency.
That is exactly the gap continuous batching in vLLM closes, and the benchmark shows it.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from lora_pipeline.config import DeployConfig, load_config
from lora_pipeline.evaluation.evaluate import resolve_adapter


class ChatRequest(BaseModel):
    model: str
    messages: list[dict[str, str]]
    max_tokens: int = 64
    temperature: float = 0.0  # greedy decoding only; kept for API compatibility

    model_config = {"extra": "ignore"}  # accept OpenAI fields we do not use (seed, ...)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from peft import PeftModel

    from lora_pipeline.config import ModelConfig
    from lora_pipeline.training.model_loading import load_base_model, load_tokenizer

    cfg = load_config(Path(os.environ.get("LORA_PIPELINE_DEPLOY_CONFIG", "configs/deploy.yaml")), DeployConfig)
    hs = cfg.hf_serve
    adapter = resolve_adapter(hs.adapter, hs.best_run_file)
    base, _ = load_base_model(ModelConfig(base_model=hs.base_model))
    app.state.model = PeftModel.from_pretrained(base, str(adapter), adapter_name="finetuned")
    app.state.model.eval()
    app.state.tokenizer = load_tokenizer(hs.base_model)
    app.state.routes = {hs.base_name: None, hs.finetuned_name: "finetuned"}
    app.state.lock = asyncio.Lock()
    yield


app = FastAPI(title="multi-LoRA OpenAI-compatible server", lifespan=lifespan)


def _generate(messages: list[dict[str, str]], adapter: str | None, max_tokens: int):
    from lora_pipeline.evaluation.hf_generate import generate

    model = app.state.model
    ctx = model.disable_adapter() if adapter is None else nullcontext()
    if adapter is not None:
        model.set_adapter(adapter)
    with ctx:
        return generate(model, app.state.tokenizer, [messages], max_new_tokens=max_tokens, batch_size=1)[0]


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    return {"object": "list", "data": [{"id": name, "object": "model"} for name in app.state.routes]}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest) -> dict[str, Any]:
    if req.model not in app.state.routes:
        raise HTTPException(404, f"unknown model {req.model!r}; available: {list(app.state.routes)}")
    async with app.state.lock:  # one generation at a time: no batching (see module docstring)
        gen = await asyncio.to_thread(_generate, req.messages, app.state.routes[req.model], req.max_tokens)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": gen.text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": gen.prompt_tokens, "completion_tokens": gen.completion_tokens,
                  "total_tokens": gen.prompt_tokens + gen.completion_tokens},
    }
