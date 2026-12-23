"""The task definition: taxonomy, prompts and the output parser."""

import pytest

from lora_pipeline.task import (
    INVALID,
    Demo,
    Taxonomy,
    build_messages,
    build_system_prompt,
    normalise,
    parse_label,
)


def test_taxonomy_shape(taxonomy):
    assert len(taxonomy.labels) == 40
    assert len(set(taxonomy.labels)) == 40
    assert "representations_and_warranties" in taxonomy.families
    assert taxonomy.family_of("Authority") == "representations_and_warranties"
    assert taxonomy.family_of("nope") == INVALID


def test_source_labels_map_to_one_category(taxonomy):
    mapping = taxonomy.source_to_label()
    assert mapping["Indemnity"] == mapping["Indemnifications"] == "Indemnification"
    assert mapping["Binding Effects"] == "Successors & Binding Effect"
    assert "Jurisdictions" not in mapping  # deliberately excluded as noisy


def test_duplicate_source_label_is_rejected(tmp_path):
    p = tmp_path / "tax.yaml"
    p.write_text(
        "categories:\n"
        "  - {name: A, family: f, definition: d, sources: [X]}\n"
        "  - {name: B, family: f, definition: d, sources: [X]}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mapped to two categories"):
        Taxonomy.load(p).source_to_label()


def test_system_prompt_lists_every_category(taxonomy):
    prompt = build_system_prompt(taxonomy)
    for label in taxonomy.labels:
        assert f"- {label}\n" in prompt + "\n"
    assert "category name only" in prompt


def test_messages_zero_and_few_shot(taxonomy):
    zero = build_messages(taxonomy, "  Delaware law governs.  ")
    assert [m["role"] for m in zero] == ["system", "user"]
    assert zero[1]["content"] == "Clause:\nDelaware law governs."

    few = build_messages(taxonomy, "q", [Demo("d1", "Notices"), Demo("d2", "Headings")])
    assert [m["role"] for m in few] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert few[2]["content"] == "Notices"
    assert few[-1]["content"] == "Clause:\nq"


@pytest.mark.parametrize(
    ("output", "label", "strict"),
    [
        ("Governing Law", "Governing Law", True),
        ("governing law", "Governing Law", False),
        ("Jurisdiction and Venue", "Jurisdiction & Venue", False),
        ("Notice", "Notices", False),
        ("Tax", "Taxes", False),
        ('The category is "Waiver of Jury Trial".', "Waiver of Jury Trial", False),
        ("**Counterparts**", "Counterparts", False),
        ("<think>hmm, maybe notices</think>Severability", "Severability", True),
    ],
)
def test_parse_valid_outputs(taxonomy, output, label, strict):
    parsed = parse_label(output, taxonomy)
    assert parsed.valid and parsed.label == label and parsed.strict is strict


@pytest.mark.parametrize(
    "output",
    [
        "",
        "I am not sure.",
        "Either Governing Law or Jurisdiction & Venue",  # hedging between two categories
        "Governing Law Notices",  # two categories written next to each other
    ],
)
def test_parse_invalid_outputs(taxonomy, output):
    parsed = parse_label(output, taxonomy)
    assert not parsed.valid and parsed.label == INVALID


def test_longer_match_wins_over_contained_label(taxonomy):
    # "Waivers" (normalised "waiver") is contained in "Waiver of Jury Trial".
    assert parse_label("Waiver of Jury Trial", taxonomy).label == "Waiver of Jury Trial"
    assert parse_label("this is a waiver of jury trial clause", taxonomy).label == "Waiver of Jury Trial"


def test_normalise():
    assert normalise("Costs & Expenses") == "cost and expense"
    assert normalise("Taxes") == normalise("tax")
    assert normalise("Use of Proceeds") == "use of proceed"
