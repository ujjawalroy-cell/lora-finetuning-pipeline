# 5. Results and what they mean

Every number here comes from files in this repository: `reports/sweep/`,
`reports/eval/`, `reports/forgetting/`, `reports/judge/`, `reports/serving/`. The
generated, table-heavy version is `reports/experiment_report.md`; this page is the
interpretation.

## 5.1 Headline

> **I fine-tuned Llama 3.1 8B with QLoRA on 1,437 SEC contract clauses and improved
> 40-way clause-classification accuracy from 77.8% to 90.6% on the held-out test set
> (macro-F1 0.761 -> 0.904) while keeping 100.7% of its general-benchmark performance.**

- Test set: 180 clauses never used for training or tuning. 95% bootstrap intervals:
  base 71.7-83.9%, fine-tuned 86.1-95.0%.
- Head to head: the adapter **fixed 27** of the base model's errors and **introduced 4**.
  McNemar's exact test: p = 3.4 x 10^-5, so the gain is not chance. Paired 95% interval
  for the improvement: +7.2 to +18.3 points.
- Selected adapter: `r8-lr2e-4-ep1` (rank 8, alpha 16, LR 2e-4, 1 epoch, q/v projections),
  3.4M trainable parameters (0.04% of the model), a 13.6 MB file.

## 5.2 The sweep: what mattered, and what did not

| run | rank | LR | epochs (planned / run) | best step | val loss | **val accuracy** | val macro-F1 |
|---|---:|---:|---|---:|---:|---:|---:|
| **r8-lr2e-4-ep1** (selected) | 8 | 2e-4 | 1 / 1.0 | 90 | 0.1014 | **92.8%** | 0.920 |
| r16-lr1e-4-ep1 | 16 | 1e-4 | 1 / 1.0 | 90 | 0.1007 | 92.2% | 0.915 |
| r16-lr5e-4-ep1 | 16 | 5e-4 | 1 / 1.0 | 90 | 0.0901 | 90.6% | 0.901 |
| r16-lr2e-4-ep3 | 16 | 2e-4 | 3 / 2.0 (early stop) | 90 | 0.0957 | 90.6% | 0.900 |
| r32-lr2e-4-ep1 | 32 | 2e-4 | 1 / 1.0 | 90 | 0.0986 | 90.0% | 0.897 |
| r16-lr2e-4-ep1 (baseline) | 16 | 2e-4 | 1 / 1.0 | 60 | 0.1003 | 89.4% | 0.892 |
| r16-lr2e-4-ep5 | 16 | 2e-4 | 5 / stopped at ~0.8 | | | not finished | |

What the sweep says:

1. **Hyperparameters barely mattered.** Six runs land within 89.4-92.8%. With 180
   validation examples, a 95% interval is about ±4 points, so the ranking among them is
   mostly noise. The honest conclusion is "any of these works"; the procedure still picks
   the top one, and the test set (untouched until then) confirms it at 90.6%.
2. **Rank 8 was enough.** The task needs the model to map knowledge it already has
   onto 40 names, a small change. Rank 32 (4x the parameters) did not help.
3. **Validation loss and validation accuracy disagree.** The run with the lowest loss
   (lr 5e-4, 0.0901) is not the most accurate. Loss rewards confidence on answers the
   model already gets right; accuracy only counts answers that flip. That is why the
   sweep selects on generated accuracy and uses loss only to pick a checkpoint within a run.
4. **More epochs did not help, and early stopping interacted with the schedule.** The
   3-epoch run's validation loss rose while its learning rate was still high (cosine over
   3 epochs), recovered to the best loss of the sweep at step 90 (0.0957), then plateaued;
   early stopping ended it at epoch 2.0. Its accuracy (90.6%) did not beat 1 epoch. The
   5-epoch run showed the same early rise and was stopped at ~0.8 epochs to save time,
   so the brief's "5 epochs" point is **not** measured. A patience long enough to cover the
   annealing phase, or early stopping on validation accuracy, would test long schedules
   more fairly.

## 5.3 Base vs fine-tuned vs retrieval few-shot (the "do we even need to fine-tune?" test)

| system | test accuracy (95% CI) | macro-F1 | strict format | prompt tokens / call |
|---|---|---:|---:|---:|
| base, zero-shot | 77.8% (71.7-83.9) | 0.761 | 77.8% | 359 |
| base + 5 retrieved solved examples | **91.1%** (86.7-95.0) | 0.906 | 91.1% | **959** |
| **fine-tuned (LoRA)** | **90.6%** (86.1-95.0) | 0.904 | 90.6% | 359 |

The most important result of the project is the middle row. **Retrieval-augmented
few-shot prompting matches the fine-tune** on accuracy: fine-tuned vs few-shot is -0.6
points, McNemar p = 1.0, fixed 6 / broke 7. On quality alone, a reviewer would be right
to ask why we trained anything.

What fine-tuning buys here is **cost and simplicity at inference**:

- 2.7x fewer prompt tokens on every call (359 vs 959): lower latency and cost, more
  requests per GPU;
- no retrieval index to build, keep fresh and serve next to the model;
- behaviour that does not depend on which examples the retriever happens to return.

What few-shot buys: no training run, and new categories can be added by adding
examples. For a taxonomy that changes often, that matters more. The honest framing for
this task: *fine-tuning matched a strong RAG baseline at a third of the prompt length.*

## 5.4 Where the gains come from

Accuracy by contract family on the test split:

| family | n | base | base + 5-shot | fine-tuned |
|---|---:|---:|---:|---:|
| representations & warranties | 50 | 66.0% | 82.0% | **88.0%** |
| financial | 17 | 52.9% | **88.2%** | 82.4% |
| employment | 18 | 83.3% | 100% | 100% |
| general provisions | 43 | 88.4% | **97.7%** | 90.7% |
| dispute resolution | 24 | 91.7% | 95.8% | 95.8% |
| risk allocation | 19 | 78.9% | 84.2% | 84.2% |
| term & termination | 9 | 88.9% | 100% | 100% |

The gains sit exactly where the task was designed to need domain conventions:
representations & warranties (+22 points) and the financial family (+29). The base
model's most frequent errors were convention errors:

| base model said | but the gold label was | times |
|---|---|---:|
| Compliance with Laws | No Conflicts | 5 |
| Taxes | Withholding | 4 |
| Organization & Existence | Capitalization | 3 |
| Organization & Existence | Authorizations | 3 |
| Benefits | Vacations | 2 |

**The regressions are over-correction.** All 4 examples the fine-tune broke are the
same story: it learned the Authority/Authorizations and Taxes/Withholding boundaries
and now over-applies them (Authority -> Authorizations 3x, Taxes -> Withholding 1x).
Its top confusion is now Authority -> Authorizations (4 of its 17 test errors). Those
two reps often appear in one sentence ("has the power and authority ... and has duly
authorized"), and the gold label follows whichever the drafter put in the heading.
More examples of exactly that pair would be the targeted next step.

## 5.5 The challenge set

| challenge type | n | base | base + 5-shot | fine-tuned |
|---|---:|---:|---:|---:|
| confusable | 10 | 60% | 90% | **100%** |
| distractor keywords | 7 | 100% | 100% | 100% |
| long, multi-topic | 5 | 100% | 100% | 100% |
| noisy formatting | 5 | 100% | 100% | 100% |
| plain English | 8 | 100% | 100% | 100% |
| short | 5 | 100% | 100% | 100% |

Two honest readings. The confusable clauses (Authority vs Authorizations, Withholding vs
Taxes, Consents vs No Conflicts) separate the systems, as designed: the base model got 6
of 10, the fine-tune all 10. The other 30 handcrafted clauses turned out to be **too easy**:
every system got them all right, including the informal "plain English" ones I expected
to break a model trained only on legalese. Written edge cases are only as hard as their
author makes them; the next version of this set should be built from the model's real
errors (the confusion table above) rather than from guesses.

## 5.6 Catastrophic forgetting

lm-evaluation-harness, base vs fine-tuned (same 4-bit weights, adapter off/on):

| task | metric | base | fine-tuned | change | retention |
|---|---|---:|---:|---:|---:|
| ARC-Easy (200) | acc_norm | 0.775 | 0.775 | +0.000 | 1.000 |
| HellaSwag (200) | acc_norm | 0.715 | 0.705 | -0.010 | 0.986 |
| WinoGrande (200) | acc | 0.750 | 0.760 | +0.010 | 1.013 |
| IFEval (60 prompts) | prompt-level strict | 0.567 | 0.583 | +0.017 | 1.029 |

**Mean retention 100.7%: no measurable forgetting.** Every change is within one or two
examples on these subsets, i.e. noise. That is expected for a rank-8 adapter on two
attention projections trained for one epoch: it changes 0.04% of the parameters and
only ~90 optimizer steps. Instruction following, the ability most at risk from training
on one-word answers, did not drop. Caveat: subsets (200 / 60 items), not full benchmarks.

## 5.7 LLM-as-judge

Judge: `gemma4:26b` (a different model family), blind, position-randomised, no gold label.

**Calibration first** (20 validation clauses, gold label vs a same-family wrong label):
the judge picked the gold label **20/20**, scored gold 4.8 vs wrong 1.25 on the 1-5
rubric, and its own category matched gold 95% of the time. Marked trustworthy.
(The same check flagged a 3B judge as untrustworthy during development, see
[03-evaluation.md](03-evaluation.md#36-llm-as-judge).)

| dataset | pairs where answers differed | fine-tuned preferred | base preferred | ties | mean score base -> fine-tuned |
|---|---:|---:|---:|---:|---|
| test | 40 of 180 | **33** | 5 | 2 | 2.45 -> **4.23** |
| challenge | 4 of 40 | **4** | 0 | 0 | 2.75 -> 5.00 |

When exactly one answer matched the gold label, the judge sided with it 93.5% of the time
(29 of 31), so it independently confirms the exact-match result. Position bias was not an
issue (the first-shown answer won 45% of judged test pairs). Of the 5 pairs where it
preferred the base model, 2 are the Authority -> Authorizations over-correction from 5.4
(the base was right); in the other 3 both models were wrong and the judge rated the
base's wrong answer as closer (e.g. "Waivers" over "Consents & Approvals" for an
amendments clause).

## 5.8 Serving

Served by `lora-pipeline hf-serve` (one 4-bit base, adapter toggled per request) on the
RTX 5060 Ti, 12 requests per level (`reports/serving/bench.md`):

| model | workload | concurrency | p50 latency | p95 latency | requests/s | output tokens/s |
|---|---|---:|---:|---:|---:|---:|
| ledgar-base | classify | 1 | 0.62 s | 0.75 s | 1.61 | 7 |
| ledgar-clause | classify | 1 | 0.70 s | 0.92 s | 1.42 | 6 |
| ledgar-clause | classify | 4 | 2.71 s | 2.93 s | 1.40 | 6 |
| ledgar-base | generate (200 tok) | 1 | 13.1 s | 20.3 s | 0.07 | 8.8 |
| ledgar-clause | generate (200 tok) | 1 | 15.5 s | 24.8 s | 0.06 | 7.6 |

- The real workload (classify) answers in **~0.7 s at p50, 0.9 s at p95**, and meets a
  10 s p95 target at concurrency 4. The adapter adds ~0.1 s (an extra low-rank matmul in
  every q/v projection).
- **Requests per second do not grow with concurrency** (1.42 -> 1.40): `hf-serve` processes
  one request at a time, so 4 concurrent users just queue (p50 0.7 s -> 2.7 s). That is
  the measured case for vLLM's continuous batching in production.
- Decoding is slow in this setup (~8 tokens/s, bitsandbytes 4-bit kernels, batch 1); it
  barely matters for a 4-token answer, and is another reason to use a dedicated server
  for generation-heavy work.

## 5.9 What I would do next

1. Mine more Authority/Authorizations and Taxes/Withholding examples; they are now the
   fine-tune's main error and LEDGAR has hundreds of each.
2. Try all-linear LoRA targets (`q,k,v,o,gate,up,down`) and a fine-tune *with* retrieved
   examples in the prompt; the two approaches are complementary.
3. Re-run the 5-epoch configuration with early stopping on validation accuracy.
4. Test on LEDGAR's natural label distribution, not the balanced one.
5. Serve through vLLM on Linux to get batching; `hf-serve` processes one request at a time.
