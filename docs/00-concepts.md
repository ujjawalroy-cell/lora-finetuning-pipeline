# 0. Concepts you need before reading the code

This page explains the ideas the pipeline is built on, using the numbers of *this*
project (Llama 3.1 8B, a 16 GB GPU, 40 contract-clause categories) so nothing stays
abstract. If you already know LoRA and QLoRA, skip to [01-dataset.md](01-dataset.md).

---

## 0.1 Three ways to make a general model do your task

| Approach | What changes | Good at | Weak at |
|---|---|---|---|
| **Prompting** (zero-/few-shot) | nothing; you write instructions and examples | quick start, no training data | conventions the model has never seen; long prompts cost latency on every call |
| **RAG** (retrieval-augmented generation) | the prompt: relevant documents or solved examples are pasted in at query time | facts that change, citing sources | teaching a *behaviour* or a *labelling convention*; context-window cost per call |
| **Fine-tuning** | the model's weights | consistent formats, house style, domain conventions, short prompts | facts that change weekly; needs curated data and evaluation discipline |

This project's task, classifying a contract clause into one of 40 categories whose
boundaries follow *drafting conventions*, is the classic case for fine-tuning:

- the categories are fixed (no changing facts to retrieve);
- the hard part is a convention, not knowledge: "Authority" (the power to sign) and
  "Authorizations" (the board approved it) are separate headings in practice, but a
  general model treats them as synonyms;
- every call should be cheap and return exactly one label.

We do not just assert this. The evaluation compares the fine-tuned model against
both alternatives: the base model zero-shot and the base model with five
*retrieved* solved examples (a RAG baseline). See [03-evaluation.md](03-evaluation.md).

## 0.2 What fine-tuning does, mechanically

A language model is a function with billions of numbers (weights). Supervised
fine-tuning (SFT) shows it input/output pairs:

```
input  (prompt):      <system: categories...> <user: Clause: This Agreement shall be governed by...>
output (completion):  Governing Law<|eot_id|>
```

and nudges the weights so that the output tokens become more likely given the input.
"More likely" is measured by the **cross-entropy loss**: minus the log-probability the
model assigned to each correct next token. A loss of 0.05 on a token means the model
gave it probability e^-0.05 ≈ 95%.

**Completion-only loss.** Each of our training examples is ~360 tokens, but only ~4
of them are the answer (`Governing`, ` Law`, `<|eot_id|>`). If the loss covered every
token, 99% of the learning signal would go into memorising the system prompt, which
is the same in every example. We compute the loss on the completion tokens only (TRL
does this automatically for prompt/completion datasets). The prompt tokens are still
processed (the answer depends on them), they just are not *graded*.

## 0.3 LoRA: train a small correction instead of the whole matrix

Full fine-tuning updates all 8 billion weights. That needs the weights, their
gradients and two Adam optimizer moments in memory: roughly 16 bytes per parameter, or
~128 GB. Not on a 16 GB card.

**LoRA** (Low-Rank Adaptation, Hu et al. 2021) freezes the original weight matrix
`W` and learns a correction that is the product of two thin matrices:

```
              d_out x d_in         d_out x r    r x d_in
W' = W  +  (alpha / r)  *   B       x      A
     frozen                 trained        trained
```

`A` starts random and `B` starts at zero, so at step 0 the model is exactly the base
model. The **rank** `r` (16 here) is tiny compared to the matrix sizes (4096), so the
update has far fewer numbers. For one attention query projection of Llama 3.1 8B:

| | shape | parameters |
|---|---|---|
| frozen `W` (q_proj) | 4096 x 4096 | 16,777,216 |
| LoRA `A` | 16 x 4096 | 65,536 |
| LoRA `B` | 4096 x 16 | 65,536 |

Over the whole model, with LoRA on the query and value projections of all 32 layers:

```
q_proj: r * (4096 + 4096) = 131,072   (per layer)
v_proj: r * (4096 + 1024) =  81,920   (v_proj outputs 1024: Llama uses 8 key/value heads, "GQA")
total:  32 layers * 212,992 = 6,815,744 trainable parameters  = 0.085% of the model
```

That is the number the training log prints. `r=8` halves it, `r=32` doubles it.

**Why does a rank-16 correction work at all?** Empirically, the change a model needs
to adapt to a narrow task lies in a low-dimensional subspace. We are not teaching
Llama what contracts are; we are teaching it *which of 40 names to say* for knowledge
it already has. That is a small change.

**alpha.** The update is scaled by `alpha / r`. With `alpha = 2r` the scale is 2 for
every rank, so changing `r` in the sweep changes the *capacity* of the update without
also changing its *size*. (That is why `configs/sweep.yaml` changes alpha with r.)

**Which matrices (`target_modules`)?** The original LoRA paper found adapting the
attention query and value projections (`q_proj`, `v_proj`) effective at the smallest
parameter count, so that is our baseline. The QLoRA paper later found that adapting
*all* linear layers (q, k, v, o, gate, up, down: 41.9M parameters at r=16) closes the
remaining gap to full fine-tuning. Trying it is one override:
`--set "lora.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]"`.

**Dropout 0.05** randomly zeroes 5% of the LoRA input activations during training, a
mild regulariser that matters with only ~1,400 examples.

**The adapter is a separate file.** After training, `A` and `B` for every adapted
matrix are saved as `adapter_model.safetensors` (~27 MB at r=16). The base model is
untouched, so one base can serve many adapters (see [04-serving.md](04-serving.md)).

## 0.4 QLoRA: keep the frozen part in 4 bits

LoRA shrinks the *trainable* part, but the frozen base still has to sit in GPU memory
for the forward and backward passes. In bf16 that is 8B x 2 bytes = 16 GB, the whole card.

**QLoRA** (Dettmers et al. 2023) stores the frozen weights in 4 bits:

- **NF4 ("NormalFloat 4")**: neural-network weights are roughly normally distributed,
  so NF4 places its 16 possible values at the quantiles of a normal distribution
  rather than evenly. Each block of 64 weights shares one scale factor.
- **Double quantisation**: those scale factors are themselves quantised, saving
  another ~0.4 bits per parameter.
- **bf16 compute**: for each matrix multiply, the needed 4-bit block is de-quantised
  to bf16 on the fly. Gradients flow through the frozen weights into the LoRA
  matrices, which PEFT keeps in fp32 (they are tiny; the saved adapter is fp32 too).
- **Paged optimizer** (`optim: paged_adamw_8bit`): the optimizer state lives in
  memory that can be paged to CPU RAM during spikes.

Memory on our RTX 5060 Ti (16 GB), measured:

| item | GB |
|---|---|
| 4-bit base model (`memory_footprint_gb` in the run manifest) | 5.2 |
| LoRA weights + gradients + 8-bit Adam state (6.8M params) | < 0.1 |
| activations at batch 4 x ~360 tokens, with gradient checkpointing | ~3 |
| peak allocated during training (`peak_gpu_mem_gb`) | ~8 |

**Gradient checkpointing** (on by default) discards most intermediate activations in
the forward pass and recomputes them during the backward pass: ~30% slower, a large
memory saving.

The checkpoint we load, `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, was saved
*already quantised* with exactly these NF4 settings: a 5.7 GB download instead of
16 GB, and it is not gated, so no Hugging Face token is needed. See
`lora_pipeline/training/model_loading.py`.

## 0.5 Chat templates: the prompt the model actually sees

Instruct models were trained on conversations in a specific text format. Llama 3.1's:

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024

You are a contracts analyst. Classify ... <|eot_id|><|start_header_id|>user<|end_header_id|>

Clause:
This Agreement shall be governed by the laws of Delaware.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

Governing Law<|eot_id|>
```

We never build this string by hand: `tokenizer.apply_chat_template(messages)` does
it. Training, evaluation and serving all start from the same `messages` list
(`task.build_messages`), so the model sees the identical format everywhere. Two
classic bugs this avoids:
- **double BOS**: the template already adds `<|begin_of_text|>`; tokenising the
  result with `add_special_tokens=True` would add a second one;
- **pad = EOS**: if padding uses the same token as end-of-turn and the training code
  masks padding by token id, the model never learns to stop. We use Llama 3.1's
  dedicated `<|finetune_right_pad_id|>` token.

## 0.6 Words you will see in the code

| term | meaning here |
|---|---|
| **epoch** | one pass over the 1,437 training examples (90 optimizer steps at batch 16) |
| **step** | one optimizer update = 4 micro-batches of 4 examples (gradient accumulation) |
| **learning rate** | how far each step moves the LoRA weights; 2e-4 is the usual LoRA default (10x a full fine-tune's) |
| **warmup / cosine schedule** | the LR ramps up over the first 5% of steps, then decays along a cosine curve to zero |
| **validation loss** | loss on the 180 validation examples; drives early stopping and checkpoint choice |
| **early stopping** | stop when validation loss has not improved for 3 evaluations in a row |
| **checkpoint** | a saved copy of the adapter (and optimizer state) at some step |
| **greedy decoding** | always take the most likely next token; makes evaluation deterministic |
| **macro-F1** | F1 per category, averaged with equal weight, so rare categories count |
| **McNemar's test** | significance test for two models scored on the *same* examples |
| **catastrophic forgetting** | losing general abilities while learning the narrow task |
| **LLM-as-judge** | a (different, ideally stronger) model grading outputs with a rubric |

Next: [01-dataset.md](01-dataset.md), building the training data.
