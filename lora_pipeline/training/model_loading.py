"""Loading the base model in 4-bit (the "Q" in QLoRA) and its tokenizer.

Why 4-bit? Llama 3.1 8B has 8 billion parameters. In bf16 (2 bytes each) the weights
alone need ~16 GB, which does not fit next to activations and optimizer state on a
16 GB consumer GPU. QLoRA (Dettmers et al., 2023) stores the *frozen* base weights in
4-bit NormalFloat (NF4, ~0.5 bytes per parameter, ~5.5 GB total) and de-quantises
them on the fly for each matrix multiply. Only the small LoRA matrices are trained;
PEFT keeps them in full fp32 precision (6.8M parameters, 27 MB, so it costs nothing).

The three QLoRA ingredients map onto BitsAndBytesConfig fields:
- NF4 data type             -> bnb_4bit_quant_type="nf4"
- double quantisation       -> bnb_4bit_use_double_quant=True (quantises the quantisation
                               constants too, saving another ~0.4 bits per parameter)
- bf16 compute              -> bnb_4bit_compute_dtype=torch.bfloat16
(The third ingredient in the paper, paged optimizers, is `optim="paged_adamw_8bit"`
in the training config.)

The default checkpoint (unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit) was saved
already quantised with exactly these settings, so loading it skips the 16 GB download
and the quantisation step. If you point `base_model` at a full-precision checkpoint
such as meta-llama/Llama-3.1-8B-Instruct, the BitsAndBytesConfig below is applied
while loading instead. Either way you end up with the same 4-bit model.
"""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from lora_pipeline.config import ModelConfig

# Llama 3.1 reserves this token for padding. Reusing EOS as the pad token is a classic
# fine-tuning bug: anything that masks padding by token id also masks the real EOS,
# the model never learns to stop, and its answers run on.
_PAD_CANDIDATES = ("<|finetune_right_pad_id|>", "<pad>", "<|pad|>")


def load_tokenizer(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None or tok.pad_token == tok.eos_token:
        vocab = tok.get_vocab()
        tok.pad_token = next((c for c in _PAD_CANDIDATES if c in vocab), tok.eos_token)
    return tok


def is_pre_quantized(model_id: str) -> bool:
    return getattr(AutoConfig.from_pretrained(model_id), "quantization_config", None) is not None


def load_base_model(cfg: ModelConfig) -> tuple[Any, dict[str, Any]]:
    """Return (model, info) where info records how the model was loaded."""
    compute_dtype = getattr(torch, cfg.compute_dtype)
    kwargs: dict[str, Any] = {
        "dtype": compute_dtype,
        "attn_implementation": cfg.attn_implementation,
        # Put the whole model on GPU 0. "auto" could spill layers to CPU, which makes
        # training silently 10x slower instead of failing loudly.
        "device_map": {"": 0} if torch.cuda.is_available() else "cpu",
    }
    pre_quantized = is_pre_quantized(cfg.base_model)
    if cfg.load_in_4bit and not pre_quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **kwargs)
    qcfg = getattr(model.config, "quantization_config", None)
    info = {
        "base_model": cfg.base_model,
        "pre_quantized_checkpoint": pre_quantized,
        "quantization": qcfg.to_dict() if hasattr(qcfg, "to_dict") else qcfg,
        "memory_footprint_gb": round(model.get_memory_footprint() / 1024**3, 2),
    }
    return model, info
