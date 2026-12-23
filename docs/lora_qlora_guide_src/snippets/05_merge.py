import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Re-load the base model in BF16 (NOT 4-bit) so the merge is done in high
# precision; merging into NF4 weights would add a second rounding error.
base = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "qlora-llama/adapter")

model = model.merge_and_unload()          # W = W0 + (alpha/r) * B @ A
model.save_pretrained("llama-merged")     # a plain HF model, no PEFT needed
AutoTokenizer.from_pretrained(MODEL_ID).save_pretrained("llama-merged")

# Alternatively keep adapters separate and hot-swap them at serving time:
#   model.load_adapter("adapters/legal", adapter_name="legal")
#   model.set_adapter("legal")
