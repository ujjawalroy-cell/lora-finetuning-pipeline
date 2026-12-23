"""Phase 3: LLM-as-judge, a blind pairwise comparison of two systems' answers.

Run it with:  lora-pipeline judge --config configs/eval.yaml
              (after `lora-pipeline eval`, which produces the answers being judged)

Exact-match accuracy says *whether* an answer equals the gold label. A judge model
adds a human-readable second opinion: is the answer defensible, and why? That matters
here because LEDGAR's gold labels come from section headings and are sometimes
debatable. A clause about "duly authorized ... legal, valid and binding" could be
headed "Authorizations" or "Enforceability" by different drafters.

How bias is kept out:
- Blind: the judge never learns which response came from which model.
- Position randomised: for every example a seeded coin flip decides whether the base
  or the fine-tuned answer is "Response 1". We report how often the judge prefers
  position 1, which should be close to 50%.
- No gold label: the judge decides the best category itself (`best_category`), so its
  verdict is independent of the labels behind the accuracy numbers.
- A different model family judges (Gemma, or GPT-4o if you have a key) than the one
  being judged (Llama), which avoids a model preferring its own outputs.
- Identical answers are recorded as ties without asking the judge (saves time).

Calibration first. Before trusting the judge, we measure it on pairs whose answer we
know: the gold label vs. a plausible wrong label from the same family. If the judge
cannot reliably pick the gold label there, its verdicts on real outputs mean little,
and the summary says so.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from collections import Counter
from typing import Any

import httpx
from rich.console import Console

from lora_pipeline.config import EvalConfig, JudgeConfig
from lora_pipeline.llm_client import chat
from lora_pipeline.task import Taxonomy, describe_taxonomy, parse_label
from lora_pipeline.utils import now_iso, read_jsonl, write_json, write_jsonl

console = Console()

JUDGE_SYSTEM = (
    "You are a senior contracts lawyer acting as an impartial evaluator. You assess how well "
    "short answers classify contract clauses. You return only JSON."
)

JUDGE_TEMPLATE = """Taxonomy (category: what it covers):
{taxonomy}

Contract clause:
<<<
{clause}
>>>

Two assistants were asked to classify this clause into exactly one taxonomy category and to answer with the category name only.

Response 1:
<<<
{r1}
>>>

Response 2:
<<<
{r2}
>>>

Score each response from 1 to 5:
5 = the best-fitting category for this clause, answered with the category name only
4 = the best-fitting category, but with extra words or formatting problems
3 = a defensible category, but a clearly better one exists in the taxonomy
2 = a wrong category that is related to the clause's topic
1 = an unrelated category, several categories, or no usable answer

First decide which taxonomy category best fits the clause. Then score each response on its own merits; the order in which they are shown must not influence you.
Return JSON only, in exactly this shape:
{{"best_category": "<category name>", "reasoning": "<two or three sentences>", "score_1": <1-5>, "score_2": <1-5>, "preferred": "1" or "2" or "tie"}}"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_verdict(text: str) -> dict[str, Any] | None:
    """Extract and validate the judge's JSON; None if it is unusable."""
    m = _JSON_RE.search(text or "")
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    try:
        s1, s2 = int(obj["score_1"]), int(obj["score_2"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (1 <= s1 <= 5 and 1 <= s2 <= 5):
        return None
    pref = str(obj.get("preferred", "")).strip().lower().replace("response", "").strip()
    if pref not in {"1", "2", "tie"}:
        pref = "1" if s1 > s2 else "2" if s2 > s1 else "tie"
    return {
        "best_category": str(obj.get("best_category", "")).strip(),
        "reasoning": str(obj.get("reasoning", "")).strip(),
        "score_1": s1,
        "score_2": s2,
        "preferred": pref,
    }


def a_goes_first(seed: int, example_id: str) -> bool:
    """Deterministic, per-example coin flip for which system is shown as Response 1."""
    return random.Random(f"{seed}:{example_id}").random() < 0.5


async def _judge_one(
    client: httpx.AsyncClient, jcfg: JudgeConfig, taxonomy_text: str, clause: str, r1: str, r2: str
) -> tuple[dict[str, Any] | None, float, str]:
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": JUDGE_TEMPLATE.format(taxonomy=taxonomy_text, clause=clause, r1=r1 or "(empty)", r2=r2 or "(empty)")},
    ]
    t0 = time.perf_counter()
    raw = ""
    for _ in range(2):  # one retry if the JSON comes back malformed
        res = await chat(client, jcfg.base_url, jcfg.model, messages, api_key=jcfg.api_key,
                         max_tokens=400, temperature=jcfg.temperature, json_mode=True,
                         reasoning_effort=jcfg.reasoning_effort)
        raw = res.text
        verdict = parse_verdict(raw) if res.ok else None
        if verdict:
            return verdict, time.perf_counter() - t0, raw
    return None, time.perf_counter() - t0, raw


async def _judge_pairs(jcfg: JudgeConfig, taxonomy_text: str, pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(jcfg.concurrency)
    done = 0

    async with httpx.AsyncClient(timeout=jcfg.timeout_s) as client:

        async def one(p: dict[str, Any]) -> dict[str, Any]:
            nonlocal done
            async with sem:
                verdict, latency, raw = await _judge_one(client, jcfg, taxonomy_text, p["clause"], p["r1"], p["r2"])
            done += 1
            if done % 10 == 0 or done == len(pairs):
                console.print(f"    judged {done}/{len(pairs)}")
            return {**p, "verdict": verdict, "judge_latency_s": round(latency, 2), "judge_raw": raw if verdict is None else None}

        return await asyncio.gather(*(one(p) for p in pairs))


# --------------------------------------------------------------------------- calibration


def calibrate(cfg: EvalConfig, taxonomy: Taxonomy) -> dict[str, Any]:
    """Gold label vs a same-family wrong label: does the judge pick the gold one?"""
    jcfg = cfg.judge
    rng = random.Random(jcfg.seed)
    val = read_jsonl(jcfg.calibration_file)  # validation split: never the test set
    sample = rng.sample(val, min(jcfg.calibration_examples, len(val)))
    by_family: dict[str, list[str]] = {}
    for c in taxonomy.categories:
        by_family.setdefault(c.family, []).append(c.name)

    pairs = []
    for row in sample:
        siblings = [lab for lab in by_family[row["family"]] if lab != row["label"]]
        wrong = rng.choice(siblings or [lab for lab in taxonomy.labels if lab != row["label"]])
        gold_first = a_goes_first(jcfg.seed, row["id"])
        pairs.append({
            "id": row["id"], "gold": row["label"], "wrong": wrong, "gold_position": "1" if gold_first else "2",
            "clause": row["input"], "r1": row["label"] if gold_first else wrong, "r2": wrong if gold_first else row["label"],
        })

    console.print(f"[bold]judge calibration[/] {len(pairs)} known-answer pairs with {jcfg.model}")
    judged = asyncio.run(_judge_pairs(jcfg, describe_taxonomy(taxonomy), pairs))
    ok = [j for j in judged if j["verdict"]]
    agree = [j["verdict"]["preferred"] == j["gold_position"] for j in ok]
    gold_scores = [j["verdict"][f"score_{j['gold_position']}"] for j in ok]
    wrong_scores = [j["verdict"][f"score_{'2' if j['gold_position'] == '1' else '1'}"] for j in ok]
    self_acc = [parse_label(j["verdict"]["best_category"], taxonomy).label == j["gold"] for j in ok]
    result = {
        "judge_model": jcfg.model,
        "n_pairs": len(pairs),
        "n_parsed": len(ok),
        "agreement_with_gold": round(sum(agree) / max(len(ok), 1), 4),
        "mean_score_gold": round(sum(gold_scores) / max(len(ok), 1), 3),
        "mean_score_wrong": round(sum(wrong_scores) / max(len(ok), 1), 3),
        "judge_best_category_accuracy": round(sum(self_acc) / max(len(ok), 1), 4),
        "prefers_position_1": round(sum(j["verdict"]["preferred"] == "1" for j in ok) / max(len(ok), 1), 4),
        "mean_latency_s": round(sum(j["judge_latency_s"] for j in judged) / max(len(judged), 1), 2),
    }
    result["trustworthy"] = result["agreement_with_gold"] >= 0.8 and result["n_parsed"] >= 0.9 * len(pairs)
    out = cfg.output_dir.parent / "judge"
    write_jsonl(out / "calibration_pairs.jsonl", judged)
    write_json(out / "calibration.json", result)
    console.print(result)
    return result


# --------------------------------------------------------------------------- main judging


def run_judge(cfg: EvalConfig, calibrate_only: bool = False, skip_calibration: bool = False,
              limit: int | None = None) -> dict[str, Any]:
    taxonomy = Taxonomy.load(cfg.taxonomy_path)
    jcfg = cfg.judge
    out = cfg.output_dir.parent / "judge"
    calibration = None if skip_calibration else calibrate(cfg, taxonomy)
    if calibrate_only:
        return {"calibration": calibration}

    summary: dict[str, Any] = {"created_at": now_iso(), "judge_model": jcfg.model, "system_a": jcfg.system_a,
                               "system_b": jcfg.system_b, "calibration": calibration, "datasets": {}}
    rng = random.Random(jcfg.seed)
    for ds in jcfg.datasets:
        pa = read_jsonl(cfg.output_dir / "predictions" / f"{jcfg.system_a}__{ds}.jsonl")
        pb = {r["id"]: r for r in read_jsonl(cfg.output_dir / "predictions" / f"{jcfg.system_b}__{ds}.jsonl")}
        rows = [(a, pb[a["id"]]) for a in pa if a["id"] in pb]
        cap = limit or jcfg.max_examples_per_dataset
        if cap and len(rows) > cap:
            rows = rng.sample(rows, cap)

        identical, pairs = [], []
        for a, b in rows:
            base = {"id": a["id"], "dataset": ds, "gold": a["label"], "a_raw": a["raw"], "b_raw": b["raw"],
                    "a_correct": a["correct"], "b_correct": b["correct"], "clause": a["input"]}
            if a["raw"].strip() == b["raw"].strip():
                identical.append({**base, "verdict": None, "outcome": "tie_identical"})
                continue
            a_first = a_goes_first(jcfg.seed, a["id"])
            pairs.append({**base, "a_position": "1" if a_first else "2",
                          "r1": a["raw"] if a_first else b["raw"], "r2": b["raw"] if a_first else a["raw"]})

        console.print(f"[bold]judge[/] {ds}: {len(pairs)} differing pairs, {len(identical)} identical (not sent)")
        judged = asyncio.run(_judge_pairs(jcfg, describe_taxonomy(taxonomy), pairs)) if pairs else []

        for j in judged:
            v = j["verdict"]
            if v is None:
                j["outcome"] = "error"
                continue
            a_pos, b_pos = j["a_position"], "2" if j["a_position"] == "1" else "1"
            j["score_a"], j["score_b"] = v[f"score_{a_pos}"], v[f"score_{b_pos}"]
            j["outcome"] = "a" if v["preferred"] == a_pos else "b" if v["preferred"] == b_pos else "tie"
            j["judge_label"] = parse_label(v["best_category"], taxonomy).label
        write_jsonl(out / f"judgments_{ds}.jsonl", identical + judged)

        ok = [j for j in judged if j["outcome"] != "error"]
        outcomes = Counter(j["outcome"] for j in ok)
        # When exactly one answer matches gold, does the judge side with it?
        decisive = [j for j in ok if j["a_correct"] != j["b_correct"] and j["outcome"] != "tie"]
        agrees = [(j["outcome"] == "a") == j["a_correct"] for j in decisive]
        summary["datasets"][ds] = {
            "n_examples": len(rows),
            "n_identical_answers": len(identical),
            "n_judged": len(ok),
            "n_errors": len(judged) - len(ok),
            f"{jcfg.system_a}_wins": outcomes.get("a", 0),
            f"{jcfg.system_b}_wins": outcomes.get("b", 0),
            "ties": outcomes.get("tie", 0),
            f"{jcfg.system_b}_win_rate": round(outcomes.get("b", 0) / max(len(ok), 1), 4),
            f"mean_score_{jcfg.system_a}": round(sum(j["score_a"] for j in ok) / max(len(ok), 1), 3),
            f"mean_score_{jcfg.system_b}": round(sum(j["score_b"] for j in ok) / max(len(ok), 1), 3),
            # None when no pair had exactly one exact-match-correct answer to side with.
            "judge_agrees_with_exact_match": round(sum(agrees) / len(agrees), 4) if agrees else None,
            "n_decisive_pairs": len(decisive),
            "judge_label_matches_gold": round(sum(j["judge_label"] == j["gold"] for j in ok) / max(len(ok), 1), 4),
            "prefers_position_1": round(sum(j["verdict"]["preferred"] == "1" for j in ok) / max(len(ok), 1), 4),
        }
        console.print(summary["datasets"][ds])
    write_json(out / "summary.json", summary)
    return summary
