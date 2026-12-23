# 4. Packaging and serving the adapter (Phase 4)

```bash
lora-pipeline export   --config configs/deploy.yaml   # adapter + model card + checksums (+ Ollama Modelfiles)
lora-pipeline hf-serve --config configs/deploy.yaml   # OpenAI-compatible server: base + adapter on :8001
lora-pipeline serve    --config configs/deploy.yaml   # A/B API + demo page on http://127.0.0.1:8000
lora-pipeline bench  --config configs/deploy.yaml   # latency, throughput, max concurrency
```

Code: `lora_pipeline/serving/` (`export.py`, `hf_server.py`, `app.py` + `static/index.html`, `bench.py`)
and `lora_pipeline/llm_client.py`.

---

## 4.1 Ship the adapter, not the model

`export` copies two files from the winning run into `artifacts/ledgar-clause-lora/adapter/`:

| file | contents |
|---|---|
| `adapter_config.json` | rank, alpha, dropout, target modules, base model name |
| `adapter_model.safetensors` | the trained `A` and `B` matrices for every adapted layer |

The selected run (r=8 on `q_proj`/`v_proj`) has 3.4M numbers stored as fp32: 13.6 MB (r=16
would be 27 MB). The base model is
5.7 GB in 4-bit and 16 GB in bf16. Keeping them separate means:

- one copy of the base can serve many task-specific adapters (vLLM and `hf-serve` switch
  adapters per request);
- shipping a new version of the task model means moving 14 MB, not 16 GB;
- the adapter can be audited, versioned and rolled back like any small artefact.

`export` also writes `manifest.json` (SHA-256 and size of each file, source run,
validation metrics), a model card `README.md`, and Ollama Modelfiles (see 4.2).

## 4.2 Three ways to serve an adapter, and what happened with each

| route | status here | how |
|---|---|---|
| **`lora-pipeline hf-serve`** (built in) | **verified on Windows**; the A/B demo and benchmark use it | one 4-bit base in GPU memory, adapter switched on or off per request |
| **vLLM** multi-LoRA | configured (`docker compose --profile vllm`), not run here | same idea, plus continuous batching; Linux + NVIDIA |
| **Ollama** `ADAPTER` line | **rejected by Ollama 0.40**: `Error: LoRA adapters are no longer supported` | merge the adapter into full-precision weights, then import (below) |

**What happened with Ollama.** The plan was the documented Ollama route: a Modelfile
with `FROM llama3.1:8b` plus `ADAPTER ./adapter`. `export` still writes it (and a
`Modelfile.base` without the `ADAPTER` line, so an A/B pair differs only by the
adapter), but `ollama create` on the installed Ollama 0.40.15 fails with
"LoRA adapters are no longer supported". Recent releases dropped runtime LoRA. `export`
now reports this instead of crashing, and the serving side moved to `hf-serve`.

To use Ollama anyway, merge first (not run here; needs the 16 GB bf16 base and ~20 GB RAM):

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained("unsloth/Meta-Llama-3.1-8B-Instruct", dtype="bfloat16")
merged = PeftModel.from_pretrained(base, "artifacts/ledgar-clause-lora/adapter").merge_and_unload()
merged.save_pretrained("artifacts/merged")
AutoTokenizer.from_pretrained("unsloth/Meta-Llama-3.1-8B-Instruct").save_pretrained("artifacts/merged")
```

then `ollama create ledgar-clause --quantize q4_K_M -f Modelfile` with `FROM ./merged` (and
the `TEMPLATE`/`SYSTEM` lines `export` generates). The merged model is a full 8B model
again (~5 GB at Q4_K_M), so you lose the "one base, many adapters" property.

**`hf-serve`** (`serving/hf_server.py`) is ~100 lines: FastAPI, the base loaded once in
4-bit, `PeftModel` on top, and an OpenAI-compatible `POST /v1/chat/completions` where
`"model": "ledgar-clause"` turns the adapter on and `"model": "ledgar-base"` runs inside
`disable_adapter()`. It serves the exact weights, quantisation and chat template the
offline evaluation measured, so deployed and evaluated answers agree. Its limitation is
deliberate and visible in the benchmark: requests are processed one at a time, with no
batching. Continuous batching is what vLLM adds.

### Training-serving skew: the chat template

A model sees *text*, and the chat template decides what that text is. Training used
Hugging Face's Llama 3.1 template, which starts every system message with:

```
Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024
```

Ollama's built-in `llama3.1` template leaves those two lines out unless tools are in
use. Same messages, different text: the deployed model would see a prompt it was never
trained on. Checked by sending identical messages through both paths and comparing
prompt token counts:

| validation example | HF tokenizer (training) | Ollama, default template | Ollama, exported `TEMPLATE` |
|---|---:|---:|---:|
| ledgar-train-37008 | 367 | 347 | **367** |
| ledgar-train-32463 | 387 | 367 | **387** |
| ledgar-train-50022 | 320 | 300 | **320** |

(Measured with the base model on a CPU-only Ollama, before the adapter route turned out to be
unavailable.) So `export` writes a `TEMPLATE` (`TRAINING_TEMPLATE` in `serving/export.py`)
that reproduces the training format; any model you serve through Ollama, merged or base,
should use it. `hf-serve` and vLLM avoid the problem by applying the model's own Hugging
Face chat template. The general lesson:
**whenever a model moves from one runtime to another, diff the rendered prompt, not just
the messages.** Token counts are a cheap first check.

A second difference would remain with a merged Ollama model: its weights are quantised as
GGUF Q4_K_M, while we trained against bitsandbytes NF4. Both are 4-bit versions of the
same weights but not bit-identical, so re-measure accuracy through the server
([03-evaluation.md](03-evaluation.md#38-checking-the-deployed-model)).

## 4.3 vLLM (production path; Linux + NVIDIA)

```bash
docker compose --profile vllm up -d vllm
```

The compose service runs:

```
vllm serve unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit --quantization bitsandbytes \
     --enable-lora --max-lora-rank 32 --max-loras 4 \
     --lora-modules ledgar-clause=/adapters/ledgar-clause
```

vLLM keeps **one** copy of the base, batches requests across adapters (continuous
batching), and selects the adapter per request by model name: `"model": "ledgar-clause"`
gets the fine-tune, `"model": "ledgar-base"` the base. Adding a second task is one more
`--lora-modules` entry, no reload. Because the base here is the same NF4 checkpoint we
trained on, there is no quantisation mismatch.

It uses the same model names and port as `hf-serve`, so the A/B server and the benchmark
work against either without a config change.

> This path was **not run** on the development machine (Windows, no Docker GPU runtime
> at the time). The configuration follows vLLM's documented flags; treat it as a
> starting point and verify on your Linux host.

## 4.4 One client for every server

`llm_client.py` speaks the OpenAI chat-completions protocol (`POST
{base_url}/chat/completions`), which Ollama (`/v1`), vLLM, llama.cpp's server and
OpenAI all implement. The evaluation harness's `openai` backend, the judge, the A/B
server and the benchmark all use it, so moving from Ollama to vLLM to a hosted API is
a URL change. It strips `<think>...</think>` blocks (some local models emit them),
retries transient errors, and returns latency and token usage with every answer.

## 4.5 The A/B comparison endpoint

`lora-pipeline serve` starts a FastAPI app (`serving/app.py`) that holds no model. It
forwards each request to the inference server under two model names and calls both
concurrently:

```bash
curl -s http://127.0.0.1:8000/v1/compare -H "Content-Type: application/json" -d '{
  "clause": "The Company has all requisite corporate power and authority to execute and deliver this Agreement.",
  "gold_label": "Authority"}'
```

```json
{"base":      {"model": "ledgar-base",   "label": "Organization & Existence", "correct": false, "latency_s": 0.41, ...},
 "finetuned": {"model": "ledgar-clause", "label": "Authority",                "correct": true,  "latency_s": 0.38, ...},
 "agree": false,
 "eval_scores": {"systems": {"base_zero_shot": {"test": {"accuracy": ...}}, "finetuned": {...}}, "judge": {...}}}
```

(Illustrative response; the labels come from the live models.)

| endpoint | purpose |
|---|---|
| `GET /` | the demo page: pick an example or paste a clause, see both answers side by side |
| `POST /v1/compare` | both answers + the offline evaluation's headline numbers; `gold_label` (optional) marks each answer right or wrong |
| `POST /v1/classify` | one answer from `base` or `finetuned` |
| `GET /v1/eval-scores` | accuracy, CI, macro-F1 per system and dataset, comparisons, judge summary |
| `GET /v1/examples` | demo clauses: test examples the fine-tune fixed, interleaved with challenge-set examples |
| `GET /v1/taxonomy`, `GET /healthz` | categories; liveness and configured models |

`eval_scores` is attached to every comparison so a single live example is never shown
without the aggregate numbers next to it. One example is an anecdote; the test-set
accuracy is the evidence.

Configuration comes from `configs/deploy.yaml` (`serve:`); the environment variables
`AB_BACKEND_URL`, `AB_API_KEY`, `AB_BASE_MODEL`, `AB_FINETUNED_MODEL` override it (that
is how docker-compose points it at the `hf-serve` container). `tests/test_app.py` checks,
with a fake backend, that both models receive byte-identical messages.

## 4.6 Benchmarking the server

`bench.py` sends `requests_per_level` (12) requests per model, workload and concurrency
level (1 and 4), with at most `concurrency` in flight, after one warm-up request (the
first call loads the model into GPU memory; it is not counted).

| metric | definition |
|---|---|
| latency p50 / p95 / p99 | request sent to full response received |
| requests/s | completed requests / wall time |
| output tokens/s | all generated tokens / wall time (server throughput) |
| per-request tokens/s | one request's tokens / its latency (what one user experiences) |
| max concurrency | highest level with p95 <= 10 s and no errors |

Two workloads, because they stress different parts of inference:

- **classify**: the real workload. ~350 prompt tokens in, ~4 tokens out. Time goes to
  *prefill* (processing the prompt); tokens/s is not meaningful, latency is.
- **generate**: a ~200-token plain-English explanation of a clause. Time goes to
  *decoding*, one token at a time; this is where tokens/s means something.

Ollama processes `OLLAMA_NUM_PARALLEL` requests per model at once and queues the rest,
so past that level p95 grows roughly linearly with concurrency. The results table is in
`reports/serving/bench.md` and the experiment report.

Next: [05-results.md](05-results.md).
