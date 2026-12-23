# 6. Packaging and reproducibility (Phases 5-6)

## 6.1 Every stage is one command

| stage | command | reads | writes |
|---|---|---|---|
| data | `lora-pipeline data` | LEDGAR parquet (downloaded once to `data/raw/`) | `data/processed/*.jsonl`, `stats.json` |
| train | `lora-pipeline train --config configs/train/base.yaml` | processed data | `outputs/runs/<run>/` |
| sweep | `lora-pipeline sweep` | `configs/sweep.yaml` | runs, `reports/sweep/`, `outputs/best_run.json` |
| evaluate | `lora-pipeline eval` | test + challenge sets, best adapter | `reports/eval/` |
| judge | `lora-pipeline judge` | `reports/eval/predictions/` | `reports/judge/` |
| forgetting | `lora-pipeline forgetting` | best adapter | `reports/forgetting/` |
| package | `lora-pipeline export` | best adapter | `artifacts/ledgar-clause-lora/` |
| serve model | `lora-pipeline hf-serve` | best adapter | (OpenAI API on :8001) |
| A/B demo | `lora-pipeline serve` | hf-serve / vLLM, `reports/eval/` | (HTTP on :8000) |
| benchmark | `lora-pipeline bench` | running server | `reports/serving/` |
| report | `lora-pipeline report` | all of the above | `reports/experiment_report.md`, `reports/figures/` |

Each command validates its YAML with Pydantic before doing any work (a typo such as
`learnig_rate` fails immediately) and accepts `--set key=value` overrides.

## 6.2 Containers

| image | Dockerfile | contents | use |
|---|---|---|---|
| serve | `docker/Dockerfile.serve` | `python:3.12-slim` + `.[serve]` (FastAPI, httpx, no PyTorch) | the A/B API |
| train | `docker/Dockerfile.train` | `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime` + `.[train,eval]` pinned by `requirements-lock.txt` | training / evaluation on a Linux GPU host |

`docker-compose.yml` wires the serving stack:

```bash
lora-pipeline export                                 # writes artifacts/ledgar-clause-lora/
docker compose up -d hf-serve ab-server              # base + adapter server, A/B API on http://localhost:8000
docker compose --profile tracking up -d mlflow       # MLflow UI on :5000 over ./mlruns
docker compose --profile judge up -d ollama          # Ollama for the LLM judge
docker compose --profile vllm up -d vllm             # alternative: vLLM multi-LoRA on :8001
docker compose --profile train run --rm trainer sweep --config configs/sweep.yaml
```

The serve image is small because the package keeps heavy imports (torch,
transformers, lm-eval) inside the functions that need them; `import lora_pipeline.cli`
never loads PyTorch.

## 6.3 Reproducibility, end to end

| what could differ | how it is pinned |
|---|---|
| data | `configs/data.yaml` + seed 42 -> identical `train/val/test.jsonl`; SHA-256s in `stats.json` and in each run's manifest |
| training config | resolved `config.yaml` saved in every run directory |
| code | git commit recorded in the manifest (once the folder is a git repo) |
| libraries | `requirements-lock.txt` (exact versions); PyTorch build in the manifest |
| hardware | GPU name, VRAM and CUDA version in the manifest |
| randomness | seeds for Python/NumPy/PyTorch/data order; greedy decoding at evaluation |
| model choice | `outputs/best_run.json` records the winner, the metric and the reason |

Known source of variation: some GPU kernels are non-deterministic, so retraining gives
losses that match to ~3 decimals rather than exactly.

## 6.4 The experiment report

`lora-pipeline report` writes `reports/experiment_report.md` from the JSON files every
stage saved. Nothing in it is typed by hand, so it cannot drift from the evidence.
It covers the sections the brief asks for: problem and why fine-tuning (with the
few-shot/RAG comparison), dataset statistics and curation, sweep results, head-to-head
with examples, the judge, and the forgetting analysis, plus serving numbers and
reproduction commands.

The figures follow a few rules worth copying: dot plots instead of bars for accuracies
(bars must start at zero, which hides 1-5 point differences; dots don't encode length),
small multiples instead of seven overlapping lines, a fixed colour per system across
every chart, and the same numbers always available as a table next to the figure.

The narrative interpretation lives in [05-results.md](05-results.md), written by a
person after reading the report.
