"""The task definition: taxonomy, prompt template and output parsing.

Everything that makes this project *a contract-clause classifier* lives in this one
module. Training, evaluation, the LLM judge and the A/B server all import from here,
which is how we guarantee that the base model and the fine-tuned model are given the
exact same prompt. To adapt the pipeline to another domain, this is the file (plus
`configs/taxonomy.yaml` and the data builder) that you would rewrite.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

INVALID = "INVALID"  # what we record when an output cannot be mapped to a category


# --------------------------------------------------------------------------- taxonomy


@dataclass(frozen=True)
class Category:
    name: str  # the exact string the model must output, e.g. "Governing Law"
    family: str  # coarser grouping used for the per-family breakdown
    definition: str  # one-line description shown in the system prompt
    sources: tuple[str, ...]  # LEDGAR labels that map onto this category


@dataclass(frozen=True)
class Taxonomy:
    categories: tuple[Category, ...]

    @classmethod
    def load(cls, path: str | Path) -> Taxonomy:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        cats = tuple(
            Category(
                name=c["name"],
                family=c["family"],
                definition=c["definition"],
                sources=tuple(c.get("sources", [])),
            )
            for c in raw["categories"]
        )
        names = [c.name for c in cats]
        if len(set(names)) != len(names):
            raise ValueError("duplicate category names in taxonomy")
        return cls(cats)

    @property
    def labels(self) -> list[str]:
        return [c.name for c in self.categories]

    @property
    def families(self) -> list[str]:
        return sorted({c.family for c in self.categories})

    def family_of(self, label: str) -> str:
        for c in self.categories:
            if c.name == label:
                return c.family
        return INVALID

    def source_to_label(self) -> dict[str, str]:
        """Map each LEDGAR source label to our (possibly merged) category name."""
        mapping: dict[str, str] = {}
        for c in self.categories:
            for s in c.sources:
                if s in mapping:
                    raise ValueError(f"source label {s!r} mapped to two categories")
                mapping[s] = c.name
        return mapping


# --------------------------------------------------------------------------- prompts
#
# The prompt is split into a system message (task + taxonomy, identical for every
# example) and a user message (just the clause). That shape matters for two reasons:
#   1. few-shot prompting can insert demonstrations as earlier user/assistant turns
#      without repeating the long taxonomy for every demonstration;
#   2. it maps one-to-one onto the "instruction / input / output" record format the
#      dataset is stored in (instruction = system message, input = clause, output = label).

SYSTEM_TEMPLATE = """You are a contracts analyst. Classify the contract clause provided by the user into exactly one of these categories:
{taxonomy}

Respond with the category name only, exactly as written above."""

USER_TEMPLATE = "Clause:\n{clause}"


def build_system_prompt(taxonomy: Taxonomy) -> str:
    """The task instructions + category names (definitions are left out on purpose).

    Listing names only is the usual zero-shot setup for LEDGAR, and it keeps every
    training example ~200 tokens shorter. That matters: the system prompt is repeated
    in every example, so it dominates training compute.
    """
    return SYSTEM_TEMPLATE.format(taxonomy="\n".join(f"- {c.name}" for c in taxonomy.categories))


def describe_taxonomy(taxonomy: Taxonomy) -> str:
    """Names with definitions, for the judge (which is not the model under test)."""
    return "\n".join(f"- {c.name}: {c.definition}" for c in taxonomy.categories)


def build_user_message(clause: str) -> str:
    return USER_TEMPLATE.format(clause=clause.strip())


@dataclass(frozen=True)
class Demo:
    """A worked example used for few-shot prompting."""

    text: str
    label: str


def build_messages(
    taxonomy: Taxonomy, clause: str, demos: Sequence[Demo] = ()
) -> list[dict[str, str]]:
    """Chat messages for one classification request.

    With no demos this is the zero-shot prompt used for the base model, for training,
    and for the fine-tuned model. With demos it becomes the few-shot (retrieval-
    augmented) baseline.
    """
    messages = [{"role": "system", "content": build_system_prompt(taxonomy)}]
    for d in demos:
        messages.append({"role": "user", "content": build_user_message(d.text)})
        messages.append({"role": "assistant", "content": d.label})
    messages.append({"role": "user", "content": build_user_message(clause)})
    return messages


# --------------------------------------------------------------------------- parsing
#
# Models do not always answer in the exact format we asked for. The base model in
# particular likes to say things like 'The category is "Governing Law".' We score
# outputs at two levels so that formatting problems and classification problems are
# visible separately:
#   strict  - the output is exactly a category name (what production code would need)
#   lenient - after normalising case, '&' vs 'and', plurals and surrounding words,
#             exactly one category is mentioned
# Accuracy is reported on the lenient parse, which is the fairer measure of whether
# the model *knew* the answer; strict accuracy is reported alongside it.

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("xes", "ches", "shes", "sses")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def normalise(text: str) -> str:
    """Canonical form used for matching: lowercase, '&'->'and', no punctuation, singular."""
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(_singular(w) for w in text.split())


@dataclass(frozen=True)
class ParsedLabel:
    label: str  # a category name, or INVALID
    valid: bool  # lenient parse found exactly one category
    strict: bool  # output was exactly a category name


def parse_label(output: str, taxonomy: Taxonomy) -> ParsedLabel:
    cleaned = _THINK_RE.sub("", output or "").strip()
    labels = taxonomy.labels

    if cleaned in labels:
        return ParsedLabel(cleaned, valid=True, strict=True)

    norm_out = normalise(cleaned)
    keys = {normalise(lab): lab for lab in labels}
    if norm_out in keys:
        return ParsedLabel(keys[norm_out], valid=True, strict=False)

    # Find every category mentioned anywhere in the output, as whole words.
    padded = f" {norm_out} "
    spans: list[tuple[int, int, str]] = []
    for key, lab in keys.items():
        # Lookarounds keep the surrounding spaces out of the match, so two categories
        # written next to each other ("Governing Law Notices") do not overlap.
        for m in re.finditer(rf"(?<= ){re.escape(key)}(?= )", padded):
            spans.append((m.start(), m.end(), lab))
    # Prefer longer matches so that "Waiver of Jury Trial" is not also read as "Waivers".
    spans.sort(key=lambda s: s[1] - s[0], reverse=True)
    chosen: list[tuple[int, int, str]] = []
    for start, end, lab in spans:
        if all(end <= s or start >= e for s, e, _ in chosen):
            chosen.append((start, end, lab))
    found = {lab for _, _, lab in chosen}
    if len(found) == 1:
        return ParsedLabel(found.pop(), valid=True, strict=False)
    return ParsedLabel(INVALID, valid=False, strict=False)  # none, or ambiguous hedging


def label_counts(labels: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for lab in labels:
        out[lab] = out.get(lab, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))
