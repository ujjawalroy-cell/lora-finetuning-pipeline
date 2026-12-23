# ledgar-clause: LoRA adapter for contract-clause classification

A LoRA adapter for **unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit** (Llama 3.1 8B Instruct) that classifies a
contract clause into one of 40 categories (see `configs/taxonomy.yaml`).
Trained with QLoRA on clauses from LEDGAR (SEC EDGAR contracts, CC BY 4.0).

## Adapter

- rank 8, alpha 16, dropout 0.05, target modules ['v_proj', 'q_proj']
- size: 13.02 MB (the base model is not included)
- source run: `outputs/runs/r8-lr2e-4-ep1`

## Evaluation

| system | dataset | accuracy | macro-F1 |
|---|---|---:|---:|
| base_zero_shot | test | 0.778 | 0.761 |
| base_zero_shot | challenge | 0.900 | 0.750 |
| base_knn_5shot | test | 0.911 | 0.906 |
| base_knn_5shot | challenge | 0.975 | 0.817 |
| finetuned | test | 0.906 | 0.904 |
| finetuned | challenge | 1.000 | 0.850 |

## Use it

Ollama:
```bash
ollama create ledgar-clause -f Modelfile
ollama run ledgar-clause "Clause:\nThis Agreement shall be governed by the laws of Delaware."
```

vLLM (Linux + CUDA):
```bash
vllm serve unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit --enable-lora --lora-modules ledgar-clause=./adapter
```

PEFT:
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM
base = AutoModelForCausalLM.from_pretrained("unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", device_map="auto")
model = PeftModel.from_pretrained(base, "./adapter")
```

The prompt must be the training prompt: the system message in `Modelfile` and a user
message of the form `Clause:\n<text>`. The model answers with a category name only.

## Limitations

- Trained on US public-company contracts (SEC filings); other jurisdictions and contract types are out of distribution.
- Gold labels come from drafters' section headings, so some categories overlap by nature.
- Not legal advice; a reviewer should confirm any classification that drives a decision.
