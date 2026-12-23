# Experiment report: QLoRA fine-tuning for contract-clause classification

_Generated 2026-11-09T22:29:18Z by `lora-pipeline report` from the files under `reports/`, `outputs/` and `data/`. Do not edit by hand; rerun the command._

## Headline

> **I fine-tuned Llama 3.1 8B Instruct on 1,437 SEC contract clauses using QLoRA and improved clause-classification accuracy from 77.8% to 90.6% while keeping 100.7% of its general-benchmark performance.**

Test split, n = 180: macro-F1 0.761 -> 0.904; the fine-tune fixed 27 of the base model's errors and introduced 4 new ones (McNemar exact p = 3.4e-05). Selected adapter: `r8-lr2e-4-ep1`.

## The problem

Classify a contract clause into one of 40 categories (governing law, indemnification, the representations & warranties of credit and M&A agreements, employment terms, ...). The categories follow drafting conventions, not dictionary meanings: "Authority" (power to sign) vs "Authorizations" (board approval) vs "Enforceability" (valid and binding) are separate headings in practice, though a general model treats them as synonyms. The comparison below includes the strongest no-training alternative, retrieval-augmented few-shot prompting, to show whether fine-tuning was needed at all. The narrative discussion is in `docs/05-results.md`.

## Dataset

Source: LEDGAR (LexGLUE, coastalcph/lex_glue, CC BY 4.0). 40 categories; 1,437 train / 180 validation / 180 test examples (stratified 80/10/10). Clause length: mean 86.9 words, 95th percentile 181, max 200.

**Curation funnel** (each row is what survives that stage):

| stage | rows |
| --- | ---: |
| raw rows | 60,000 |
| in taxonomy | 39,575 |
| after length filter | 33,767 |
| (removed) exact dupes with conflicting labels | 2 |
| after exact dedupe | 32,932 |
| sampled after within label dedupe | 1,800 |
| (removed) removed in final dedupe pass | 3 |
| final | 1,797 |

**Examples per family:**

| family | examples |
| --- | ---: |
| representations and warranties | 495 |
| general provisions | 450 |
| dispute resolution | 225 |
| financial | 180 |
| employment | 180 |
| risk allocation | 179 |
| term and termination | 88 |

**Leakage check:** cosine similarity (TF-IDF) between each held-out clause and its nearest training clause. Near-duplicates (>= 0.85) were removed before splitting, so the last column must be 0.

| splits | max | p99 | mean | >= 0.85 |
| --- | ---: | ---: | ---: | ---: |
| val vs train | 0.842 | 0.8322 | 0.3329 | 0 |
| test vs train | 0.8378 | 0.8034 | 0.3399 | 0 |
| test vs val | 0.739 | 0.6786 | 0.2167 | 0 |

**Challenge set:** 40 handcrafted clauses: confusable (10), plain english (8), distractor keywords (7), short (5), noisy format (5), long multi topic (5).

## Training setup

- Base model: `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` (4-bit nf4, double quantisation True, compute dtype bfloat16); 5.21 GB in GPU memory.
- Hardware: NVIDIA GeForce RTX 5060 Ti (15.93 GB), CUDA 12.8, Python 3.12.13, Windows-11-10.0.26200-SP0.
- Libraries: torch 2.11.0+cu128, transformers 5.22.2, peft 0.21.2, trl 1.17.1, accelerate 1.15.0, bitsandbytes 0.50.2, datasets 5.1.0.
- Tokens per training example: mean 360.2, max 579; loss on the answer tokens only (completion-only loss).

## Hyperparameter sweep

| run | rank | alpha | lr | epochs (planned / done) | best step | early stop | val loss | val acc | val macro-F1 | train min | peak GPU GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r8-lr2e-4-ep1 | 8 | 16 | 2e-04 | 1 / 1.00 | 90 | no | 0.1014 | 92.8% | 0.920 | 16.2 | 8.19 |
| r16-lr1e-4-ep1 | 16 | 32 | 1e-04 | 1 / 1.00 | 90 | no | 0.1007 | 92.2% | 0.915 | 15.2 | 8.2 |
| r16-lr5e-4-ep1 | 16 | 32 | 5e-04 | 1 / 1.00 | 90 | no | 0.0901 | 90.6% | 0.901 | 15.4 | 8.2 |
| r16-lr2e-4-ep3 | 16 | 32 | 2e-04 | 3 / 2.00 | 90 | yes | 0.0957 | 90.6% | 0.900 | 30.5 | 8.2 |
| r32-lr2e-4-ep1 | 32 | 64 | 2e-04 | 1 / 1.00 | 90 | no | 0.0986 | 90.0% | 0.897 | 15.2 | 8.2 |
| r16-lr2e-4-ep1 | 16 | 32 | 2e-04 | 1 / 1.00 | 60 | no | 0.1003 | 89.4% | 0.892 | 15.6 | 8.2 |

**Selected:** `r8-lr2e-4-ep1`: highest val_accuracy on the validation split among 6 sweep runs (ties broken by lower eval_loss); the test split was not used.

![sweep_curves](figures/sweep_curves.png)

![sweep_val_accuracy](figures/sweep_val_accuracy.png)

Every run trains 3,407,872 parameters (0.042% of the model) when r = 16; the 4-bit base stays frozen.

## Base vs fine-tuned

| system | dataset | n | accuracy | 95% CI | strict acc. | macro-F1 | valid output | prompt tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base, zero-shot | test | 180 | 77.8% | 71.7% – 83.9% | 77.8% | 0.761 | 97.2% | 359 |
| Base, zero-shot | challenge | 40 | 90.0% | 80.0% – 97.5% | 90.0% | 0.750 | 100.0% | 304 |
| Base + 5 retrieved examples | test | 180 | 91.1% | 86.7% – 95.0% | 91.1% | 0.906 | 98.3% | 959 |
| Base + 5 retrieved examples | challenge | 40 | 97.5% | 92.5% – 100.0% | 97.5% | 0.817 | 100.0% | 819 |
| Fine-tuned (LoRA) | test | 180 | 90.6% | 86.1% – 95.0% | 90.6% | 0.904 | 98.9% | 359 |
| Fine-tuned (LoRA) | challenge | 40 | 100.0% | 100.0% – 100.0% | 100.0% | 0.850 | 100.0% | 304 |

**Fine-tuned (LoRA) vs Base, zero-shot**

| dataset | n | accuracy change | 95% CI | fixed | broken | both right | both wrong | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test | 180 | +12.8 pts | [+7.2, +18.3] | 27 | 4 | 136 | 13 | 3.4e-05 |
| challenge | 40 | +10.0 pts | [+2.5, +20.0] | 4 | 0 | 36 | 0 | 0.12 |

**Fine-tuned (LoRA) vs Base + 5 retrieved examples**

| dataset | n | accuracy change | 95% CI | fixed | broken | both right | both wrong | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test | 180 | -0.6 pts | [-4.4, +3.3] | 6 | 7 | 157 | 10 | 1 |
| challenge | 40 | +2.5 pts | [+0.0, +7.5] | 1 | 0 | 39 | 0 | 1 |

![accuracy_by_group](figures/accuracy_by_group.png)

Accuracy by family (test):

| family | n | Base, zero-shot | Base + 5 retrieved examples | Fine-tuned (LoRA) |
| --- | ---: | ---: | ---: | ---: |
| dispute resolution | 24 | 91.7% | 95.8% | 95.8% |
| employment | 18 | 83.3% | 100.0% | 100.0% |
| financial | 17 | 52.9% | 88.2% | 82.3% |
| general provisions | 43 | 88.4% | 97.7% | 90.7% |
| representations and warranties | 50 | 66.0% | 82.0% | 88.0% |
| risk allocation | 19 | 79.0% | 84.2% | 84.2% |
| term and termination | 9 | 88.9% | 100.0% | 100.0% |

Accuracy by challenge type (challenge):

| challenge type | n | Base, zero-shot | Base + 5 retrieved examples | Fine-tuned (LoRA) |
| --- | ---: | ---: | ---: | ---: |
| confusable | 10 | 60.0% | 90.0% | 100.0% |
| distractor keywords | 7 | 100.0% | 100.0% | 100.0% |
| long multi topic | 5 | 100.0% | 100.0% | 100.0% |
| noisy format | 5 | 100.0% | 100.0% | 100.0% |
| plain english | 8 | 100.0% | 100.0% | 100.0% |
| short | 5 | 100.0% | 100.0% | 100.0% |

Examples fixed by the fine-tune, test (27 total):

- gold **Taxes**; base said *Compliance with Laws*, fine-tuned said *Taxes*. "The Guarantor has filed all tax returns required to be filed and has paid all taxes shown thereon to be due, including interest and penalties, which are not being contested in good faith and by appropriate proceedings an..."
- gold **Capitalization**; base said *Organization & Existence*, fine-tuned said *Capitalization*. "As of the Closing Date but prior to the issuance of any Units pursuant to this Agreement, the authorized and issued and outstanding capital stock of the Company consists solely of (i) 200,000,000 shares of Common Stock, ..."
- gold **Vacations**; base said *Benefits*, fine-tuned said *Vacations*. "The Officer may take such weeks of vacation time as authorized by the Bank's personnel policies and at such periods during each year as the Chief Executive Officer of the Corporation and the Officer shall determine from ..."
- gold **Vacations**; base said *Benefits*, fine-tuned said *Vacations*. "The Executive shall not be eligible to earn, and shall not earn, paid vacation or any other paid time off. Rather, the Company expects the CEO to determine for himself, consistent with his responsibilities, how much time..."
- gold **Benefits**; base said *Termination*, fine-tuned said *Benefits*. "Executive's medical and dental insurance benefits shall cease on July 31, 20 1 6, subject to Executive's right to continue his health insurance under COBRA. Executive's participation in all benefits and incidents of emp ..."
- gold **Termination**; base said *INVALID*, fine-tuned said *Termination*. "The PRSUs are intended to align your long-term interests with the long-term interests of the Company. If you engage in certain activities discussed below, either during employment with the Company or after such employmen..."

Examples broken by the fine-tune (regressions), test (4 total):

- gold **Authority**; base said *Authority*, fine-tuned said *Authorizations*. "(a) Each of the Lender Parties hereby irrevocably appoints JPMCB to act on its behalf as the Administrative Agent hereunder and under the other Loan Documents and authorizes the Administrative Agent to take such actions ..."
- gold **Taxes**; base said *Taxes*, fine-tuned said *Withholding*. "The consideration and payment set forth in Section 4.03 shall be paid without deduction of any taxes levied against such consideration and payment imposed by any applicable tax authority; provided, however, that each Par..."
- gold **Authority**; base said *Authority*, fine-tuned said *Authorizations*. "Each of the Lenders and the Issuing Banks hereby irrevocably appoints the Administrative Agent as its agent and authorizes the Administrative Agent to take such actions on its behalf, including execution of the other Fin..."
- gold **Authority**; base said *Authority*, fine-tuned said *Authorizations*. "Landlord and Tenant each represent and warrant to the other that this Amendment has been duly authorized, executed and delivered by and on behalf of each party hereto and constitutes the valid and binding agreement of La..."

Examples fixed by the fine-tune, challenge (4 total):

- gold **Authority**; base said *Organization & Existence*, fine-tuned said *Authority*. "The Seller has all requisite corporate power and authority to execute and deliver this Agreement, to perform its obligations hereunder and to consummate the transactions contemplated hereby."
- gold **Authorizations**; base said *Organization & Existence*, fine-tuned said *Authorizations*. "The execution, delivery and performance by the Company of this Agreement have been duly authorized by all necessary corporate action on the part of the Company, including the approval of its Board of Directors, and no ot..."
- gold **No Conflicts**; base said *Compliance with Laws*, fine-tuned said *No Conflicts*. "Neither the execution and delivery of this Agreement nor the consummation of the Merger will (a) violate any provision of the certificate of incorporation or bylaws of Parent, (b) result in a breach of or default under a..."
- gold **Taxes**; base said *Compliance with Laws*, fine-tuned said *Taxes*. "Each of the Company and its Subsidiaries has timely filed all income and other material tax returns required to be filed by it, and all taxes shown as due on such returns have been paid in full."

Examples broken by the fine-tune (regressions), challenge (0 total):

- none

Most frequent confusions on the test split:

| system | gold | predicted | count |
| --- | ---: | ---: | ---: |
| Base, zero-shot | No Conflicts | Compliance with Laws | 5 |
| Base, zero-shot | Withholding | Taxes | 4 |
| Base, zero-shot | Capitalization | Organization & Existence | 3 |
| Base, zero-shot | Authorizations | Organization & Existence | 3 |
| Base, zero-shot | Vacations | Benefits | 2 |
| Fine-tuned (LoRA) | Authority | Authorizations | 4 |
| Fine-tuned (LoRA) | Amendments | Consents & Approvals | 2 |
| Fine-tuned (LoRA) | Taxes | Withholding | 2 |
| Fine-tuned (LoRA) | Publicity | Non-Disparagement | 1 |
| Fine-tuned (LoRA) | Confidentiality | INVALID | 1 |


## LLM-as-judge

**Calibration** (20 validation clauses, gold label vs a same-family wrong label, judge `gemma4:26b`): picked the gold label 100.0% of the time; mean score 4.80 (gold) vs 1.25 (wrong); the judge's own category matched gold 95.0%; preferred position 1 65.0%. Verdict: trustworthy.

| dataset | examples | identical answers | judged | Fine-tuned (LoRA) wins | Base, zero-shot wins | ties | score finetuned | score base_zero_shot | agrees with exact match | prefers position 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test | 180 | 140 | 40 | 33 | 5 | 2 | 4.22 | 2.45 | 93.5% | 45.0% |
| challenge | 40 | 36 | 4 | 4 | 0 | 0 | 5.00 | 2.75 | 100.0% | 50.0% |

Scores (1-5) are averaged over the judged pairs, i.e. the examples where the two models answered differently; identical answers are counted as ties without a judge call.

## Catastrophic forgetting

| task | metric | base | fine-tuned | change | retention | drop > 0.02 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arc_easy | acc_norm | 0.7750 | 0.7750 | +0.0000 | 1.000 | no |
| hellaswag | acc_norm | 0.7150 | 0.7050 | -0.0100 | 0.986 | no |
| winogrande | acc | 0.7500 | 0.7600 | +0.0100 | 1.013 | no |
| ifeval | prompt_level_strict_acc | 0.5667 | 0.5833 | +0.0167 | 1.029 | no |

Mean retention across tasks: **100.7%**. Subsets evaluated: knowledge_and_commonsense: ['arc_easy', 'hellaswag', 'winogrande'] (limit 200), instruction_following: ['ifeval'] (limit 60).

## Serving

Packaged adapter: 13.02 MB (rank 8, ['v_proj', 'q_proj']), base `llama3.1:8b` served by Ollama as `ledgar-clause`.

| model | workload | concurrency | p50 s | p95 s | req/s | output tok/s | tok/s per request | errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ledgar-base | classify | 1 | 0.622 | 0.747 | 1.614 | 7.1 | 7.048 | 0 |
| ledgar-base | classify | 4 | 2.379 | 2.523 | 1.634 | 7.2 | 1.873 | 0 |
| ledgar-base | generate | 1 | 13.133 | 20.332 | 0.069 | 8.8 | 8.836 | 0 |
| ledgar-base | generate | 4 | 53.341 | 62.559 | 0.07 | 8.9 | 2.252 | 0 |
| ledgar-clause | classify | 1 | 0.695 | 0.915 | 1.424 | 5.8 | 5.759 | 0 |
| ledgar-clause | classify | 4 | 2.705 | 2.933 | 1.401 | 5.7 | 1.429 | 0 |
| ledgar-clause | generate | 1 | 15.455 | 24.81 | 0.06 | 7.6 | 7.099 | 0 |
| ledgar-clause | generate | 4 | 42.519 | 62.336 | 0.084 | 10.6 | 2.717 | 0 |

- `ledgar-base` / classify: highest concurrency with p95 <= 10.0 s and no errors = **4**
- `ledgar-base` / generate: highest concurrency with p95 <= 10.0 s and no errors = **None**
- `ledgar-clause` / classify: highest concurrency with p95 <= 10.0 s and no errors = **4**
- `ledgar-clause` / generate: highest concurrency with p95 <= 10.0 s and no errors = **None**

## Reproduce

```bash
lora-pipeline data --config configs/data.yaml
lora-pipeline sweep --config configs/sweep.yaml
lora-pipeline eval --config configs/eval.yaml
lora-pipeline judge --config configs/eval.yaml
lora-pipeline forgetting --config configs/eval.yaml
lora-pipeline export --config configs/deploy.yaml
lora-pipeline bench --config configs/deploy.yaml
lora-pipeline report
```

Data fingerprints (SHA-256): train `c04dcb6ac1f2`; val `4e248f53ea35`; test `3fd652f1b86c`.
