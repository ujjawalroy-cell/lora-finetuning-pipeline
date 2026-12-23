"""Follow one clause through the whole pipeline and print what each stage does to it.

    python scripts/trace_example.py                      # a test clause the fine-tune fixed
    python scripts/trace_example.py ledgar-train-41275   # any id from data/processed/*.jsonl

Stages shown:
  1. the raw LEDGAR row          (data/raw/ledgar_train.parquet)
  2. cleaning                    (lora_pipeline/data/clean.py)
  3. the JSONL record            (data/processed/<split>.jsonl)
  4. the training example        (prompt / completion messages, training/train.py)
  5. the text the model reads    (tokenizer.apply_chat_template)
  6. tokens and the loss mask    (which tokens the loss is computed on)
  7. what each system answered   (reports/eval/predictions/)
  8. the same clause through the A/B API
Needs the tokenizer (downloaded on first use) and, for stage 7, `lora-pipeline eval`.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from lora_pipeline.data.build import LEDGAR_LABELS  # noqa: E402
from lora_pipeline.data.clean import clean_text  # noqa: E402
from lora_pipeline.task import Taxonomy, build_messages  # noqa: E402
from lora_pipeline.utils import read_jsonl  # noqa: E402

BASE_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"


def section(n: int, title: str) -> None:
    print(f"\n{'=' * 78}\n{n}. {title}\n{'=' * 78}")


def wrap(text: str, width: int = 78, indent: str = "   ") -> str:
    return textwrap.fill(text, width=width, initial_indent=indent, subsequent_indent=indent)


def find_record(example_id: str | None) -> tuple[str, dict]:
    splits = {s: read_jsonl(ROOT / "data" / "processed" / f"{s}.jsonl") for s in ("train", "val", "test")}
    if example_id is None:
        # Default: a test clause the fine-tune got right and the base model got wrong.
        pred_dir = ROOT / "reports" / "eval" / "predictions"
        base_p, ft_p = pred_dir / "base_zero_shot__test.jsonl", pred_dir / "finetuned__test.jsonl"
        if base_p.exists() and ft_p.exists():
            ft = {r["id"]: r for r in read_jsonl(ft_p)}
            fixed = [b["id"] for b in read_jsonl(base_p) if not b["correct"] and ft.get(b["id"], {}).get("correct")]
            if fixed:
                example_id = fixed[0]
        example_id = example_id or splits["test"][0]["id"]
    for split, rows in splits.items():
        for r in rows:
            if r["id"] == example_id:
                return split, r
    raise SystemExit(f"{example_id} not found in data/processed/*.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("example_id", nargs="?")
    args = ap.parse_args()

    taxonomy = Taxonomy.load(ROOT / "configs" / "taxonomy.yaml")
    split, rec = find_record(args.example_id)
    _, source_split, idx = rec["id"].split("-")

    section(1, f"Raw LEDGAR row  ({rec['id']}: LEDGAR {source_split} split, row {idx})")
    raw = pd.read_parquet(ROOT / "data" / "raw" / f"ledgar_{source_split}.parquet").iloc[int(idx)]
    print(f"   LEDGAR label id {int(raw['label'])} = {LEDGAR_LABELS[int(raw['label'])]!r}")
    print(wrap(repr(raw["text"])))

    section(2, "Cleaning (clean_text) and mapping onto our taxonomy")
    cleaned = clean_text(raw["text"])
    specials = {"U+FFFD replacement char": "�", "curly quotes": "‘’“”",
                "non-breaking spaces": " "}
    counts = {name: sum(raw["text"].count(ch) for ch in chars) for name, chars in specials.items()}
    print(f"   fixed by clean_text: {counts}; text changed: {cleaned != raw['text']}; "
          f"length {len(raw['text'].split())} -> {len(cleaned.split())} words")
    print(f"   LEDGAR {rec['source_label']!r} -> our category {rec['label']!r} (family {rec['family']})")

    section(3, f"The JSONL record (data/processed/{split}.jsonl)")
    shown = {**rec, "instruction": rec["instruction"][:90] + " ... (the 40 category names)"}
    print(textwrap.indent(json.dumps(shown, indent=2, ensure_ascii=False), "   "))

    section(4, "The training example: TRL's prompt/completion format")
    prompt = build_messages(taxonomy, rec["input"])
    completion = [{"role": "assistant", "content": rec["output"]}]
    for m in prompt + completion:
        body = m["content"] if m["role"] != "system" else m["content"][:120] + " ..."
        print(f"   [{m['role']}] {body!r}")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    section(5, "The text the model actually reads (chat template applied)")
    text = tok.apply_chat_template(prompt + completion, tokenize=False)
    system_start = text.index("You are a contracts analyst")
    print(textwrap.indent(text[:system_start + 60] + " ...[categories]...\n" + text[text.index("<|eot_id|><|start_header_id|>user"):], "   "))

    section(6, "Tokens and the loss mask")
    prompt_ids = tok.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
    full_ids = tok.apply_chat_template(prompt + completion, tokenize=True)
    prompt_ids = prompt_ids["input_ids"] if hasattr(prompt_ids, "keys") else prompt_ids
    full_ids = full_ids["input_ids"] if hasattr(full_ids, "keys") else full_ids
    answer = full_ids[len(prompt_ids):]
    print(f"   prompt tokens: {len(prompt_ids)}   answer tokens: {len(answer)}   total: {len(full_ids)}")
    print(f"   answer tokens, one by one: {[tok.decode([t]) for t in answer]}")
    print(f"   loss is computed on {len(answer)} of {len(full_ids)} tokens "
          f"({100 * len(answer) / len(full_ids):.1f}%); the other {len(prompt_ids)} are context only")

    section(7, "What each system answered (reports/eval/predictions)")
    pred_dir = ROOT / "reports" / "eval" / "predictions"
    found = False
    for p in sorted(pred_dir.glob(f"*__{'test' if split == 'test' else split}.jsonl")):
        for r in read_jsonl(p):
            if r["id"] == rec["id"]:
                mark = "correct" if r["correct"] else "wrong"
                print(f"   {p.stem.split('__')[0]:<16} -> {r['raw']!r:<36} ({mark}; {r.get('prompt_tokens', '?')} prompt tokens)")
                found = True
    if not found:
        print("   (no predictions for this example; run `lora-pipeline eval`, which covers the test split)")

    section(8, "The same clause through the A/B API (lora-pipeline serve)")
    body = json.dumps({"clause": rec["input"][:80] + "...", "gold_label": rec["label"]})
    print(f"   curl -s http://127.0.0.1:8000/v1/compare -H 'Content-Type: application/json' -d '{body}'")


if __name__ == "__main__":
    main()
