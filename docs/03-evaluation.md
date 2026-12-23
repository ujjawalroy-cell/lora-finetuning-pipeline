# 3. Evaluating and comparing models (Phase 3)

```bash
lora-pipeline eval       --config configs/eval.yaml   # base vs fine-tuned (vs few-shot) on test + challenge
lora-pipeline judge      --config configs/eval.yaml   # blind pairwise LLM judge, with calibration first
lora-pipeline forgetting --config configs/eval.yaml   # general benchmarks before/after (lm-eval-harness)
```

Code: `lora_pipeline/evaluation/`. `evaluate.py` is the harness, `metrics.py` the
statistics, `judge.py` the LLM judge, `forgetting.py` the lm-eval-harness wrapper,
`retrieval.py` the few-shot baseline.

---

## 3.1 What "a fair comparison" requires

A claim like "the fine-tune improved accuracy from X to Y" is only as good as the
comparison behind it. The harness holds everything constant except the adapter:

| held constant | how |
|---|---|
| the prompt | `task.build_messages` builds it for every system, in training and evaluation alike |
| the weights | the `hf` backend loads the 4-bit base **once**; the base systems run inside `model.disable_adapter()`, the fine-tuned system with the adapter switched on |
| decoding | greedy (`do_sample=False`), `max_new_tokens=24`, same batch code |
| scoring | one parser (`task.parse_label`) and one metrics module for every system |
| the examples | the same 180 test clauses and 40 challenge clauses, compared example by example |

## 3.2 The systems being compared

`configs/eval.yaml` defines three:

| system | model | prompt | the question it answers |
|---|---|---|---|
| `base_zero_shot` | base | the training prompt | what does the model do out of the box? (the baseline the brief asks for) |
| `base_knn_5shot` | base | training prompt + the 5 most similar **training** clauses as solved examples | could we skip fine-tuning and just use retrieval (RAG) + few-shot? |
| `finetuned` | base + adapter from `outputs/best_run.json` | the training prompt | the candidate |

The few-shot baseline (`retrieval.py`) retrieves by TF-IDF cosine similarity from the
**train split only**, so a test clause never sees itself or another held-out clause. The
retrieved examples go in as earlier user/assistant turns, most similar last. It is the
strongest no-training alternative a sceptical reviewer would propose, and it costs ~5x
the prompt tokens on every call, a trade-off the report quantifies.

## 3.3 Turning an output into a score

Models do not always answer in the requested format. The base model in particular
sometimes writes `The category is "Governing Law".` `task.parse_label` scores each
output at two levels:

- **strict**: the output is exactly a category name (what production code needs);
- **lenient**: after normalising case, `&` vs `and`, singular/plural and surrounding
  words, *exactly one* category is mentioned. Hedging between two categories ("Either
  Governing Law or Jurisdiction & Venue") counts as invalid. Overlapping names are
  resolved longest-first, so "Waiver of Jury Trial" is not also read as "Waivers".

**Accuracy is reported on the lenient parse** (did the model know the answer?), with
strict accuracy and the valid-output rate next to it (did it follow the format?).
That keeps "the fine-tune fixed the formatting" separate from "the fine-tune fixed
the classification".

## 3.4 Metrics

Per system and dataset (`summary.json`):

| metric | meaning |
|---|---|
| `accuracy` + `accuracy_ci95` | share of correct answers, with a 95% bootstrap interval (resample the examples 2,000 times) |
| `strict_accuracy` | correct *and* exactly a category name |
| `valid_rate` | share of outputs that map to any category |
| `macro_f1` | F1 per category averaged with equal weight, so the 4-example categories count as much as any other |
| `per_label` | precision / recall / F1 / support for every category |
| `by_family`, `by_challenge_type` | accuracy per family (test) and per failure mode (challenge set) |
| `top_confusions` | the most frequent (gold, predicted) error pairs |
| `mean_prompt_tokens` | prompt size per call: the cost side of few-shot prompting |

## 3.5 Head-to-head: helped, hurt, and is it significant?

For each pair in `comparisons:` (`base_zero_shot` vs `finetuned`, and `base_knn_5shot`
vs `finetuned`), `metrics.head_to_head` lines the two systems up example by example:

```
                    fine-tuned right   fine-tuned wrong
base right          both_correct       b_broke_a   <- regressions ("hurt")
base wrong          b_fixed_a          both_wrong
                    ^ "helped"
```

- **helped / hurt lists**: every example the fine-tune fixed and every one it broke, with
  both answers and the clause text (`comparison_<a>__vs__<b>.md`). Read the hurt list.
  A model that fixes 30 examples and breaks 10 is a different story from one that fixes
  20 and breaks none, even at the same net accuracy.
- **McNemar's exact test**: both systems answered the *same* examples, so comparing two
  independent accuracies (and their intervals) wastes information. Only the discordant
  pairs (`b_fixed_a`, `b_broke_a`) tell the models apart. If the models were equally good,
  each discordant example would be equally likely to fall either way, so the count is
  binomial(n, 0.5). The p-value is the chance of a split at least this lopsided.
- **Paired bootstrap interval** for the accuracy difference: resample *examples* (keeping
  each pair together) 2,000 times.

## 3.6 LLM-as-judge

Exact match against a gold label is strict in a way that can be unfair. LEDGAR's labels
are drafters' headings, so some clauses could carry either of two headings. A judge
model gives a second, human-readable opinion with reasons.

**Design** (`judge.py`), one choice per known source of bias:

| risk | mitigation |
|---|---|
| the judge favours a model it can identify | blind: responses are just "Response 1" and "Response 2" |
| position bias (LLMs often favour the first answer) | a seeded coin flip per example decides the order; we report how often position 1 wins |
| the judge echoes the gold label | the judge never sees it; it states its own `best_category` first |
| self-preference | a different model family judges (Gemma 4 locally, or GPT-4o via `judge.base_url`) than the Llama being judged |
| wasted calls | identical answers are recorded as ties without calling the judge |

The judge returns JSON: `best_category`, `reasoning` (2-3 sentences), `score_1`,
`score_2` (1-5 rubric) and `preferred`. The rubric:

```
5 = the best-fitting category, answered with the category name only
4 = the best-fitting category, but with extra words or formatting problems
3 = a defensible category, but a clearly better one exists in the taxonomy
2 = a wrong category that is related to the clause's topic
1 = an unrelated category, several categories, or no usable answer
```

**Calibrate before you trust it.** An earlier project in this series found an 8B judge
scored good answers 1-2 out of 5 until it was calibrated. So `judge` first runs
`calibrate()`: 40 validation clauses, each paired as (gold label, a wrong label from the
same family) in random order. If the judge cannot reliably pick the gold label when we
know the answer, its verdicts on real outputs mean little. The calibration block records:
agreement with gold, mean score for gold vs wrong, the judge's own accuracy, and position
bias. Below 80% agreement the summary marks the judge `trustworthy: false`.

This check earned its place while the pipeline was being tested. With `llama3.2` (3B)
as a stand-in judge, calibration showed a judge that *named the right category in its own
reasoning* and then scored the gold label and the wrong label 5/5 alike, preferring
whichever was shown first. The summary flagged it `trustworthy: false`. Without the
calibration step, that judge's "verdicts" would have looked like real evidence.

Local "thinking" models (Gemma 4, Qwen 3.x) reason before answering by default, which
makes each call several times slower. `judge.reasoning_effort: none` turns that off
through the OpenAI-compatible API (Ollama maps it to `think: false`); the rubric already
asks for written reasoning in the JSON.

**What the summary reports** per dataset: wins for each system, ties, mean 1-5 scores on
the judged (differing) pairs, how often the judge sides with exact match when exactly
one answer matches gold, and the position-1 preference rate.

## 3.7 Catastrophic forgetting

Fine-tuning on one narrow task can erode general ability. A model trained to answer
with a category name might stop following other instructions, or lose some world
knowledge. `forgetting.py` runs EleutherAI's **lm-evaluation-harness** on the base and
the fine-tuned model:

| group | tasks | scored by | why |
|---|---|---|---|
| knowledge & common sense | `arc_easy`, `hellaswag`, `winogrande` (200 each) | log-likelihood of the answer options; no generation | broad knowledge and reasoning |
| instruction following | `ifeval` (60 prompts, chat template, up to 384 new tokens) | programmatic checks ("use exactly 3 bullet points", "no commas") | the ability most at risk from training on one-word answers |

**Retention** for a task = fine-tuned score / base score; the headline reports the mean.
The summary also flags any task that dropped by more than 2 points.

As in the main evaluation, the base model is loaded once, wrapped with the adapter, and
evaluated inside `disable_adapter()` for the base numbers. `limit` keeps the run under
about half an hour; the full tasks are much larger (HellaSwag has 10,042 items), so
treat sub-point differences as noise.

## 3.8 Checking the *deployed* model

The `hf` backend measures the adapter in the exact training setup. The deployed model
can differ: Ollama runs the base in GGUF Q4_K_M, not bitsandbytes NF4, and applies the
adapter at inference time. After deployment, re-measure through the server:

```bash
lora-pipeline eval --config configs/eval.yaml --set backend=openai \
  --set output_dir=reports/eval_ollama --systems base_zero_shot --systems finetuned
```

The `openai` backend sends the identical messages to any OpenAI-compatible endpoint
(Ollama, vLLM). If deployed accuracy is well below the offline number, the export or
the quantisation format is the suspect, not the training.

Next: [04-serving.md](04-serving.md).
