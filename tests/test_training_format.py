"""The training data format (needs the [train] extra; skipped otherwise)."""

import pytest

pytest.importorskip("trl")

from lora_pipeline.task import build_messages  # noqa: E402
from lora_pipeline.training.train import _step_of, to_prompt_completion  # noqa: E402


def test_prompt_completion_matches_inference_prompt(taxonomy):
    row = {"input": "Delaware law governs.", "output": "Governing Law"}
    ex = to_prompt_completion(row, taxonomy)
    # The training prompt must be byte-for-byte the prompt used at evaluation/serving time.
    assert ex["prompt"] == build_messages(taxonomy, row["input"])
    assert ex["completion"] == [{"role": "assistant", "content": "Governing Law"}]


def test_step_parsing():
    assert _step_of("outputs/runs/x/checkpoints/checkpoint-120") == 120
    assert _step_of(None) is None
