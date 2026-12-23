"""Phase 5: assemble the experiment report from every stage's saved outputs.

Run it with:  lora-pipeline report

Nothing in the report is typed by hand: every number is read from a JSON file that a
pipeline stage wrote, so the report can be regenerated at any time and always agrees
with the evidence in the repository. Sections whose stage has not been run yet say so.

Inputs                                   Section
  data/processed/stats.json              Dataset
  reports/sweep/sweep_results.json       Hyperparameter sweep (+ training-curve figure)
  outputs/best_run.json                  Selected configuration
  reports/eval/summary.json              Base vs fine-tuned (+ per-group figure)
  reports/eval/comparison_*.json         Helped / hurt examples
  reports/judge/summary.json             LLM-as-judge
  reports/forgetting/summary.json        Catastrophic forgetting
  reports/serving/bench.json             Serving performance
  artifacts/*/manifest.json              Packaged adapter
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from lora_pipeline.utils import now_iso, read_json, read_jsonl

# Chart styling: the validated reference palette (first three categorical slots) and
# recessive chrome. See docs/06-reporting.md for why these choices.
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SLOT = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a"}
SYSTEM_COLOR = {"finetuned": SLOT["blue"], "base_zero_shot": SLOT["orange"], "base_knn_5shot": SLOT["aqua"]}
SYSTEM_NAME = {"finetuned": "Fine-tuned (LoRA)", "base_zero_shot": "Base, zero-shot",
               "base_knn_5shot": "Base + 5 retrieved examples"}
DPI = 150
PX = 72 / DPI  # one pixel in points at this DPI


def _load(path: str | Path) -> Any:
    p = Path(path)
    return read_json(p) if p.exists() else None


def _pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def _table(headers: list[str], rows: list[list[Any]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(headers) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


# --------------------------------------------------------------------------- figures


def _style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1 * PX)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=1 * PX, linestyle="-")
    ax.set_axisbelow(True)


def _fmt_factor(key: str, value: float) -> str:
    if key == "lora_r":
        return f"r = {value:g}"
    if key == "learning_rate":
        return "lr " + f"{value:.0e}".replace("e-0", "e-")
    return f"{value:g} epoch" + ("" if value == 1 else "s")


FACTORS = (("lora_r", "LoRA rank"), ("learning_rate", "Learning rate"), ("num_train_epochs", "Epochs"))


def _factor_panels(results: list[dict[str, Any]]) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """One panel per swept factor: the baseline (first sweep entry) plus the runs that
    differ from it in that factor only. Blue is always the baseline; the other runs take
    orange then aqua in ascending order of the swept value (three validated slots)."""
    if not results:
        return []
    base = results[0]
    panels = []
    for key, title in FACTORS:
        others = [k for k, _ in FACTORS if k != key]
        runs = [r for r in results if all(r.get(o) == base.get(o) for o in others)]
        if len({r.get(key) for r in runs}) < 2:
            continue
        variants = sorted((r for r in runs if r is not base), key=lambda r: r[key])[:2]
        entries = [(base["run_name"], _fmt_factor(key, base[key]) + " (baseline)", "blue")]
        entries += [(r["run_name"], _fmt_factor(key, r[key]), c) for r, c in zip(variants, ("orange", "aqua"), strict=False)]
        entries.sort(key=lambda e: next(r[key] for r in runs if r["run_name"] == e[0]))
        fixed = ", ".join(_fmt_factor(k, base[k]) for k, _ in FACTORS if k != key)
        panels.append((f"{title} ({fixed})", entries))
    return panels


def _sweep_curves(results: list[dict[str, Any]], out: Path) -> Path | None:
    """Validation loss vs epoch, one small multiple per factor (rank / learning rate / epochs)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = _factor_panels(results)
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 3.4), dpi=DPI, sharey=True)
    axes = [axes] if len(panels) == 1 else list(axes)
    fig.patch.set_facecolor(SURFACE)
    drew = False
    for ax, (title, runs) in zip(axes, panels, strict=True):
        _style_axes(ax)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        for name, label, color in runs:
            hist_path = Path("outputs/runs") / name / "log_history.json"
            if not hist_path.exists():
                continue
            pts = [(e["epoch"], e["eval_loss"]) for e in read_json(hist_path) if "eval_loss" in e]
            if not pts:
                continue
            xs, ys = zip(*pts, strict=True)
            ax.plot(xs, ys, color=SLOT[color], linewidth=2 * PX, solid_capstyle="round", label=label)
            i = min(range(len(ys)), key=ys.__getitem__)  # mark the selected (lowest-loss) checkpoint
            ax.plot([xs[i]], [ys[i]], "o", color=SLOT[color], markersize=10 * PX,
                    markeredgecolor=SURFACE, markeredgewidth=2 * PX)
            drew = True
        ax.set_xlabel("epoch", color=INK_2, fontsize=8)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper right")
    axes[0].set_ylabel("validation loss (answer tokens)", color=INK_2, fontsize=8)
    fig.suptitle("Validation loss during training; dots mark the checkpoint kept", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    if not drew:
        plt.close(fig)
        return None
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


def _sweep_dots(results: list[dict[str, Any]], best: str, out: Path) -> Path | None:
    """Validation accuracy per run with a 95% bootstrap interval (how much is noise?)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lora_pipeline.evaluation.metrics import bootstrap_ci

    rows = []
    for r in results:
        p = Path("outputs/runs") / r["run_name"] / "val_predictions.jsonl"
        lo, hi = bootstrap_ci([x["correct"] for x in read_jsonl(p)], 2000, 0) if p.exists() else (None, None)
        rows.append((r["run_name"], r["val_accuracy"], lo, hi))
    if not rows:
        return None
    rows.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(rows) + 1.0), dpi=DPI)
    fig.patch.set_facecolor(SURFACE)
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    for y, (name, acc, lo, hi) in enumerate(rows):
        if lo is not None:
            ax.plot([lo, hi], [y, y], color=MUTED, linewidth=1 * PX)
        ax.plot([acc], [y], "o", color=SLOT["blue"], markersize=10 * PX, markeredgecolor=SURFACE, markeredgewidth=2 * PX)
        tag = "  selected" if name == best else ""
        # Label past the right end of the interval line, so text never sits on a mark.
        ax.annotate(f"{100 * acc:.1f}%{tag}", (hi if hi is not None else acc, y), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8,
                    color=INK if tag else INK_2, fontweight="bold" if tag else "normal")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    lo_all = min((r[2] for r in rows if r[2] is not None), default=min(r[1] for r in rows))
    x0 = max(0.0, math.floor((lo_all - 0.02) * 20) / 20)  # round down to a multiple of 5%
    ax.set_xticks([round(x0 + 0.05 * i, 2) for i in range(round((1.0 - x0) / 0.05) + 1)])
    ax.set_xlim(x0, 1.08)  # set after the ticks (set_xticks can widen the limits); room for labels
    ax.spines["bottom"].set_bounds(x0, 1.0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("validation accuracy (lines: 95% bootstrap interval)", color=INK_2, fontsize=8)
    ax.set_title("Sweep runs ranked by validation accuracy", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


def _group_dots(summary: dict[str, Any], out: Path) -> Path | None:
    """Accuracy per contract family (test) and per challenge type, one dot per system."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    systems = [s for s in ("base_zero_shot", "base_knn_5shot", "finetuned") if s in summary.get("systems", {})]
    panels = [("test", "by_family", "Test split, by contract family"),
              ("challenge", "by_challenge_type", "Challenge set, by edge-case type")]
    panels = [p for p in panels if all(p[0] in summary["systems"][s] for s in systems)]
    if not systems or not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 3.9), dpi=DPI)
    axes = [axes] if len(panels) == 1 else list(axes)
    fig.patch.set_facecolor(SURFACE)
    for ax, (ds, key, title) in zip(axes, panels, strict=True):
        _style_axes(ax)
        ax.grid(axis="y", visible=False)
        groups = sorted(summary["systems"][systems[-1]][ds][key])
        # Inverted y axis: groups read alphabetically top to bottom, and within a group the
        # systems appear in legend order (first entry on top).
        ax.invert_yaxis()
        offsets = {s: (i - (len(systems) - 1) / 2) * 0.2 for i, s in enumerate(systems)}
        for s in systems:
            g = summary["systems"][s][ds][key]
            ys = [i + offsets[s] for i in range(len(groups))]
            ax.plot([g[k]["accuracy"] for k in groups], ys, "o", color=SYSTEM_COLOR[s], markersize=9 * PX,
                    markeredgecolor=SURFACE, markeredgewidth=2 * PX, label=SYSTEM_NAME[s], linestyle="none")
        n = summary["systems"][systems[0]][ds][key]
        ax.set_yticks(range(len(groups)), [f"{k.replace('_', ' ')}  (n={n[k]['n']})" for k in groups])
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xlim(0, 1.02)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- sections


def _headline(ev, fg, best_run) -> list[str]:
    if not ev or "finetuned" not in ev.get("systems", {}):
        return ["_Run the evaluation to generate the headline._"]
    base = ev["systems"]["base_zero_shot"]["test"]
    ft = ev["systems"]["finetuned"]["test"]
    comp = ev.get("comparisons", {}).get("base_zero_shot__vs__finetuned", {}).get("test", {})
    retention = fg.get("mean_retention") if fg else None
    n_train = None
    stats = _load("data/processed/stats.json")
    if stats:
        n_train = stats["files"]["train"]["rows"]
    keep = f" while keeping {_pct(retention)} of its general-benchmark performance" if retention else ""
    return [
        f"> **I fine-tuned Llama 3.1 8B Instruct on {n_train:,} SEC contract clauses using QLoRA and improved "
        f"clause-classification accuracy from {_pct(base['accuracy'])} to {_pct(ft['accuracy'])}{keep}.**",
        "",
        f"Test split, n = {ft['n']}: macro-F1 {base['macro_f1']:.3f} -> {ft['macro_f1']:.3f}; "
        f"the fine-tune fixed {comp.get('b_fixed_a', '?')} of the base model's errors and introduced "
        f"{comp.get('b_broke_a', '?')} new ones (McNemar exact p = {comp.get('mcnemar_p', float('nan')):.2g}). "
        f"Selected adapter: `{best_run['run_name'] if best_run else '?'}`.",
    ]


def _dataset_section(stats) -> list[str]:
    if not stats:
        return ["_Run `lora-pipeline data`._"]
    f = stats["funnel"]
    rows = [[("(removed) " if ("removed" in k or "conflicting" in k) else "") + k.replace("_", " "), f"{v:,}"]
            for k, v in f.items()]
    fam = [[k.replace("_", " "), v] for k, v in sorted(stats["per_family"].items(), key=lambda kv: -kv[1])]
    leak = [[k.replace("_", " "), v["max"], v["p99"], v["mean"], v["n_at_or_above_threshold"]]
            for k, v in stats["leakage"].items()]
    files = stats["files"]
    out = [
        f"Source: {stats['source']}. {stats['n_labels']} categories; "
        f"{files['train']['rows']:,} train / {files['val']['rows']:,} validation / {files['test']['rows']:,} test "
        f"examples (stratified 80/10/10). Clause length: mean {stats['words']['mean']} words, "
        f"95th percentile {stats['words']['p95']:.0f}, max {stats['words']['max']}.",
        "", "**Curation funnel** (each row is what survives that stage):", "", _table(["stage", "rows"], rows), "",
        "**Examples per family:**", "", _table(["family", "examples"], fam), "",
        f"**Leakage check:** cosine similarity (TF-IDF) between each held-out clause and its nearest training "
        f"clause. Near-duplicates (>= {stats['config']['dedupe_threshold']}) were removed before splitting, so "
        "the last column must be 0.", "",
        _table(["splits", "max", "p99", "mean", f">= {stats['config']['dedupe_threshold']}"], leak),
    ]
    challenge = Path("data/benchmark/challenge.jsonl")
    if challenge.exists():
        from collections import Counter

        types = Counter(r["challenge_type"] for r in read_jsonl(challenge))
        out += ["", f"**Challenge set:** {sum(types.values())} handcrafted clauses: "
                + ", ".join(f"{k.replace('_', ' ')} ({v})" for k, v in types.most_common()) + "."]
    return out


def _sweep_section(sweep, best_run, figs: Path) -> list[str]:
    if not sweep:
        return ["_Run `lora-pipeline sweep`._"]
    rows = sorted(sweep, key=lambda r: -r["val_accuracy"])
    table = _table(
        ["run", "rank", "alpha", "lr", "epochs (planned / done)", "best step", "early stop", "val loss",
         "val acc", "val macro-F1", "train min", "peak GPU GB"],
        [[r["run_name"], r["lora_r"], r["lora_alpha"], f"{r['learning_rate']:.0e}",
          f"{r['num_train_epochs']:g} / {r['epochs_completed']:.2f}", r["best_step"],
          "yes" if r["stopped_early"] else "no", f"{r['eval_loss']:.4f}", _pct(r["val_accuracy"]),
          f"{r['val_macro_f1']:.3f}", f"{r['train_seconds'] / 60:.1f}", r["peak_gpu_mem_gb"]] for r in rows],
    )
    out = [table, ""]
    if best_run:
        out += [f"**Selected:** `{best_run['run_name']}`: {best_run['reason']}.", ""]
    c = _sweep_curves(sweep, figs / "sweep_curves.png")
    d = _sweep_dots(sweep, best_run["run_name"] if best_run else "", figs / "sweep_val_accuracy.png")
    for p in (c, d):
        if p:
            out += [f"![{p.stem}](figures/{p.name})", ""]
    first = rows[0]
    out += [f"Every run trains {first['trainable_params']:,} parameters ({first['trainable_pct']:.3f}% of the model) "
            "when r = 16; the 4-bit base stays frozen."]
    return out


def _eval_section(ev, figs: Path) -> list[str]:
    if not ev:
        return ["_Run `lora-pipeline eval`._"]
    rows = []
    for s, per_ds in ev["systems"].items():
        for ds, m in per_ds.items():
            ci = m.get("accuracy_ci95") or [None, None]
            rows.append([SYSTEM_NAME.get(s, s), ds, m["n"], _pct(m["accuracy"]), f"{_pct(ci[0])} – {_pct(ci[1])}",
                         _pct(m.get("strict_accuracy")), f"{m['macro_f1']:.3f}", _pct(m.get("valid_rate")),
                         f"{m.get('mean_prompt_tokens', 0):.0f}"])
    out = [_table(["system", "dataset", "n", "accuracy", "95% CI", "strict acc.", "macro-F1", "valid output",
                   "prompt tokens"], rows), ""]
    for key, per_ds in ev.get("comparisons", {}).items():
        a, b = key.split("__vs__")
        out += [f"**{SYSTEM_NAME.get(b, b)} vs {SYSTEM_NAME.get(a, a)}**", ""]
        crow = []
        for ds, h in per_ds.items():
            d = h["accuracy_diff"]
            crow.append([ds, h["n"], f"{100 * d['diff']:+.1f} pts", f"[{100 * d['ci_low']:+.1f}, {100 * d['ci_high']:+.1f}]",
                         h["b_fixed_a"], h["b_broke_a"], h["both_correct"], h["both_wrong"], f"{h['mcnemar_p']:.2g}"])
        out += [_table(["dataset", "n", "accuracy change", "95% CI", "fixed", "broken", "both right", "both wrong",
                        "McNemar p"], crow), ""]
    g = _group_dots(ev, figs / "accuracy_by_group.png")
    if g:
        out += [f"![{g.stem}](figures/{g.name})", ""]
    # Per-family / per-type tables (the table view behind the figure).
    systems = [s for s in ("base_zero_shot", "base_knn_5shot", "finetuned") if s in ev["systems"]]
    for ds, key, title in (("test", "by_family", "family"), ("challenge", "by_challenge_type", "challenge type")):
        if not all(ds in ev["systems"][s] and key in ev["systems"][s][ds] for s in systems):
            continue
        groups = sorted(ev["systems"][systems[0]][ds][key])
        trows = [[k.replace("_", " "), ev["systems"][systems[0]][ds][key][k]["n"],
                  *[_pct(ev["systems"][s][ds][key][k]["accuracy"]) for s in systems]] for k in groups]
        out += [f"Accuracy by {title} ({ds}):", "", _table([title, "n", *[SYSTEM_NAME[s] for s in systems]], trows), ""]
    comp_path = Path("reports/eval/comparison_base_zero_shot__vs__finetuned.json")
    if comp_path.exists():
        comp = read_json(comp_path)
        for ds in ("test", "challenge"):
            if ds not in comp:
                continue
            for title, k in (("fixed by the fine-tune", "helped"), ("broken by the fine-tune (regressions)", "hurt")):
                items = comp[ds][k][:6]
                out += [f"Examples {title}, {ds} ({len(comp[ds][k])} total):", ""]
                if not items:
                    out += ["- none", ""]
                    continue
                for ex in items:
                    text = ex["text"].replace("\n", " ")
                    out.append(f"- gold **{ex['gold']}**; base said *{ex['a_pred']}*, fine-tuned said *{ex['b_pred']}*. "
                               f"\"{text[:220]}{'...' if len(text) > 220 else ''}\"")
                out.append("")
        conf_rows = []
        for s in ("base_zero_shot", "finetuned"):
            for c in ev["systems"].get(s, {}).get("test", {}).get("top_confusions", [])[:5]:
                conf_rows.append([SYSTEM_NAME[s], c["gold"], c["pred"], c["count"]])
        if conf_rows:
            out += ["Most frequent confusions on the test split:", "", _table(["system", "gold", "predicted", "count"], conf_rows), ""]
    return out


def _judge_section(js) -> list[str]:
    if not js:
        return ["_Run `lora-pipeline judge`._"]
    out = []
    cal = js.get("calibration")
    if cal:
        verdict = "trustworthy" if cal["trustworthy"] else "NOT trustworthy enough to rely on"
        out += [f"**Calibration** ({cal['n_pairs']} validation clauses, gold label vs a same-family wrong label, "
                f"judge `{cal['judge_model']}`): picked the gold label {_pct(cal['agreement_with_gold'])} of the time; "
                f"mean score {cal['mean_score_gold']:.2f} (gold) vs {cal['mean_score_wrong']:.2f} (wrong); "
                f"the judge's own category matched gold {_pct(cal['judge_best_category_accuracy'])}; "
                f"preferred position 1 {_pct(cal['prefers_position_1'])}. Verdict: {verdict}.", ""]
    a, b = js["system_a"], js["system_b"]
    rows = []
    for ds, d in js["datasets"].items():
        rows.append([ds, d["n_examples"], d["n_identical_answers"], d["n_judged"], d[f"{b}_wins"], d[f"{a}_wins"],
                     d["ties"], f"{d[f'mean_score_{b}']:.2f}", f"{d[f'mean_score_{a}']:.2f}",
                     _pct(d["judge_agrees_with_exact_match"]), _pct(d["prefers_position_1"])])
    out += [_table(["dataset", "examples", "identical answers", "judged", f"{SYSTEM_NAME.get(b, b)} wins",
                    f"{SYSTEM_NAME.get(a, a)} wins", "ties", f"score {b}", f"score {a}", "agrees with exact match",
                    "prefers position 1"], rows), "",
            "Scores (1-5) are averaged over the judged pairs, i.e. the examples where the two models answered "
            "differently; identical answers are counted as ties without a judge call."]
    return out


def _forgetting_section(fg) -> list[str]:
    if not fg:
        return ["_Run `lora-pipeline forgetting`._"]
    from lora_pipeline.evaluation.forgetting import fmt

    rows = [[t["task"], t["metric"].split(",")[0], fmt(t["base"], ".4f"), fmt(t["finetuned"], ".4f"),
             fmt(t["delta"], "+.4f"), fmt(t["retention"], ".3f"), "yes" if t["significant_drop"] else "no"]
            for t in fg["tasks"]]
    limits = ", ".join(f"{g['name']}: {g['tasks']} (limit {g['limit']})" for g in fg["groups"])
    return [_table(["task", "metric", "base", "fine-tuned", "change", "retention", f"drop > {fg['significant_drop_threshold']}"], rows),
            "", f"Mean retention across tasks: **{_pct(fg['mean_retention'])}**. Subsets evaluated: {limits}."]


def _serving_section(bench, manifest) -> list[str]:
    out = []
    if manifest:
        out += [f"Packaged adapter: {manifest['adapter_size_mb']} MB (rank {manifest['lora']['r']}, "
                f"{manifest['lora']['target_modules']}), base `{manifest['ollama_base']}` served by Ollama as "
                f"`{manifest['name']}`.", ""]
    if not bench:
        return out + ["_Run `lora-pipeline bench`._"]
    rows = []
    for res in bench["results"]:
        for lv in res["levels"]:
            rows.append([res["model"], res["workload"], lv["concurrency"], lv["p50_s"], lv["p95_s"], lv["requests_per_s"],
                         lv["output_tokens_per_s"], lv["per_request_tokens_per_s_p50"], lv["errors"]])
    out += [_table(["model", "workload", "concurrency", "p50 s", "p95 s", "req/s", "output tok/s", "tok/s per request", "errors"], rows), ""]
    for res in bench["results"]:
        out.append(f"- `{res['model']}` / {res['workload']}: highest concurrency with p95 <= {bench['p95_slo_s']} s "
                   f"and no errors = **{res['max_concurrency_within_slo']}**")
    return out


def write_report(out_path: str | Path = "reports/experiment_report.md") -> Path:
    out_path = Path(out_path)
    figs = out_path.parent / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    stats = _load("data/processed/stats.json")
    sweep = _load("reports/sweep/sweep_results.json")
    best_run = _load("outputs/best_run.json")
    ev = _load("reports/eval/summary.json")
    js = _load("reports/judge/summary.json")
    fg = _load("reports/forgetting/summary.json")
    bench = _load("reports/serving/bench.json")
    manifests = sorted(Path("artifacts").glob("*/manifest.json"))
    manifest = read_json(manifests[0]) if manifests else None
    best_manifest = _load(Path("outputs/runs") / best_run["run_name"] / "manifest.json") if best_run else None

    env = (best_manifest or {}).get("environment", {})
    parts = [
        "# Experiment report: QLoRA fine-tuning for contract-clause classification", "",
        f"_Generated {now_iso()} by `lora-pipeline report` from the files under `reports/`, `outputs/` and "
        "`data/`. Do not edit by hand; rerun the command._", "",
        "## Headline", "", *_headline(ev, fg, best_run), "",
        "## The problem", "",
        "Classify a contract clause into one of 40 categories (governing law, indemnification, the "
        "representations & warranties of credit and M&A agreements, employment terms, ...). The categories "
        "follow drafting conventions, not dictionary meanings: \"Authority\" (power to sign) vs "
        "\"Authorizations\" (board approval) vs \"Enforceability\" (valid and binding) are separate headings "
        "in practice, though a general model treats them as synonyms. The comparison below includes the "
        "strongest no-training alternative, retrieval-augmented few-shot prompting, to show whether "
        "fine-tuning was needed at all. The narrative discussion is in `docs/05-results.md`.", "",
        "## Dataset", "", *_dataset_section(stats), "",
        "## Training setup", "",
    ]
    if best_manifest:
        q = best_manifest["model_loading"].get("quantization") or {}
        parts += [
            f"- Base model: `{best_manifest['model_loading']['base_model']}` "
            f"(4-bit {q.get('bnb_4bit_quant_type', 'nf4')}, double quantisation "
            f"{q.get('bnb_4bit_use_double_quant')}, compute dtype {q.get('bnb_4bit_compute_dtype')}); "
            f"{best_manifest['model_loading']['memory_footprint_gb']} GB in GPU memory.",
            f"- Hardware: {env.get('gpu', '?')} ({env.get('gpu_total_memory_gb', '?')} GB), CUDA {env.get('cuda', '?')}, "
            f"Python {env.get('python', '?')}, {env.get('platform', '?')}.",
            "- Libraries: " + ", ".join(f"{k} {v}" for k, v in env.get("packages", {}).items()) + ".",
            f"- Tokens per training example: mean {best_manifest['tokens']['mean']}, max {best_manifest['tokens']['max']}; "
            "loss on the answer tokens only (completion-only loss).",
            "",
        ]
    parts += [
        "## Hyperparameter sweep", "", *_sweep_section(sweep, best_run, figs), "",
        "## Base vs fine-tuned", "", *_eval_section(ev, figs), "",
        "## LLM-as-judge", "", *_judge_section(js), "",
        "## Catastrophic forgetting", "", *_forgetting_section(fg), "",
        "## Serving", "", *_serving_section(bench, manifest), "",
        "## Reproduce", "",
        "```bash",
        "lora-pipeline data --config configs/data.yaml",
        "lora-pipeline sweep --config configs/sweep.yaml",
        "lora-pipeline eval --config configs/eval.yaml",
        "lora-pipeline judge --config configs/eval.yaml",
        "lora-pipeline forgetting --config configs/eval.yaml",
        "lora-pipeline export --config configs/deploy.yaml",
        "lora-pipeline bench --config configs/deploy.yaml",
        "lora-pipeline report",
        "```", "",
    ]
    if stats:
        parts += ["Data fingerprints (SHA-256): " + "; ".join(f"{k} `{v['sha256'][:12]}`" for k, v in stats["files"].items()) + "."]
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return out_path

