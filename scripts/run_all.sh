#!/usr/bin/env bash
# Runs the whole pipeline end to end (Linux / macOS / Git Bash).
#   ./scripts/run_all.sh                 # everything
#   SKIP_SWEEP=1 ./scripts/run_all.sh    # reuse finished training runs
# Needs: an activated venv with `pip install -e ".[train,eval,serve]"`, and Ollama running
# with llama3.1:8b and the judge model pulled.
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1

step() { echo; echo "=== $1 ==="; shift; lora-pipeline "$@"; }

step "Phase 1: dataset" data --config configs/data.yaml
[[ "${SKIP_SWEEP:-0}" == 1 ]] || step "Phase 2: sweep" sweep --config configs/sweep.yaml
# GPU stages run one at a time: training, evaluation and Ollama must not share VRAM.
step "Phase 3: evaluation" eval --config configs/eval.yaml
[[ "${SKIP_FORGETTING:-0}" == 1 ]] || step "Phase 3: forgetting" forgetting --config configs/eval.yaml
[[ "${SKIP_JUDGE:-0}" == 1 ]] || step "Phase 3: judge" judge --config configs/eval.yaml
step "Phase 4: export + ollama create" export --config configs/deploy.yaml
step "Phase 4: benchmark" bench --config configs/deploy.yaml
step "Phase 5: report" report
echo; echo "Done. Start the demo with: lora-pipeline serve"
