"""Batched greedy generation with a Hugging Face model (with or without an adapter).

Used in two places: right after training (validation accuracy for the sweep) and by
the evaluation harness's `hf` backend. Three details are easy to get wrong:

1. Left padding. A batch of prompts has different lengths, so the shorter ones are
   padded. For generation the padding must go on the *left*; otherwise the model is
   asked to continue from pad tokens and produces garbage for the shorter prompts.
2. No second BOS token. `apply_chat_template` already writes `<|begin_of_text|>`,
   so the tokenizer call uses `add_special_tokens=False`.
3. Greedy decoding (`do_sample=False`). Evaluation should be deterministic, so two
   runs of the same model on the same data give the same score.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float  # batch wall time divided by batch size (amortised)


def generate(
    model,
    tokenizer,
    conversations: Sequence[Sequence[dict[str, str]]],
    *,
    max_new_tokens: int = 24,
    batch_size: int = 16,
    max_batch_tokens: int | None = None,
    on_batch: Callable[[int], None] | None = None,
) -> list[Generation]:
    """Generate one answer per conversation.

    `batch_size` caps how many prompts go through the model together; `max_batch_tokens`
    (optional) also caps batch size x longest prompt, so batches of long prompts (e.g.
    5-shot prompts, ~5x longer) shrink automatically instead of exhausting GPU memory.
    """
    import torch  # imported here so the OpenAI-compatible path never needs PyTorch

    with torch.inference_mode():
        return _generate(model, tokenizer, conversations, max_new_tokens, batch_size, max_batch_tokens, on_batch)


def make_batches(lengths: Sequence[int], batch_size: int, max_batch_tokens: int | None) -> list[list[int]]:
    """Group indices, shortest first, into batches within both limits.

    Sorting by length means each batch holds prompts of similar size: less padding,
    less wasted compute. Callers restore the original order afterwards.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches: list[list[int]] = []
    current: list[int] = []
    for i in order:
        # Prompts are sorted, so lengths[i] is the longest in the batch if it joins.
        fits = max_batch_tokens is None or (len(current) + 1) * lengths[i] <= max_batch_tokens
        if current and (len(current) >= batch_size or not fits):
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


def _generate(model, tokenizer, conversations, max_new_tokens, batch_size, max_batch_tokens, on_batch) -> list[Generation]:
    tokenizer.padding_side = "left"
    texts = [
        tokenizer.apply_chat_template(list(c), tokenize=False, add_generation_prompt=True)
        for c in conversations
    ]
    lengths = [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
    results: list[Generation | None] = [None] * len(texts)
    was_training = model.training
    model.eval()
    eos_ids = model.generation_config.eos_token_id
    for idx in make_batches(lengths, batch_size, max_batch_tokens):
        enc = tokenizer(
            [texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        t0 = time.perf_counter()
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_ids,
        )
        dt = time.perf_counter() - t0
        new_tokens = out[:, enc["input_ids"].shape[1] :]
        for row, i in enumerate(idx):
            toks = new_tokens[row]
            n_new = int((toks != tokenizer.pad_token_id).sum())
            results[i] = Generation(
                text=tokenizer.decode(toks, skip_special_tokens=True).strip(),
                prompt_tokens=int(enc["attention_mask"][row].sum()),
                completion_tokens=n_new,
                latency_s=dt / len(idx),
            )
        if on_batch:
            on_batch(len(idx))
    if was_training:
        model.train()
    return [r for r in results if r is not None]
