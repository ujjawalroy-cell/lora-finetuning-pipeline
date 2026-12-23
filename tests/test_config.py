"""Config loading, validation and command-line overrides."""

import pytest
from pydantic import ValidationError

from lora_pipeline.config import (
    DataConfig,
    DeployConfig,
    EvalConfig,
    SweepConfig,
    TrainConfig,
    TrainingParams,
    load_config,
    parse_overrides,
)


def test_parse_overrides_types():
    o = parse_overrides(["lora.r=8", "training.learning_rate=1e-4", "x.flag=true",
                         "lora.target_modules=[q_proj, k_proj]", "run_name=abc"])
    assert o == {"lora.r": 8, "training.learning_rate": 1e-4, "x.flag": True,
                 "lora.target_modules": ["q_proj", "k_proj"], "run_name": "abc"}


def test_parse_overrides_rejects_garbage():
    with pytest.raises(ValueError):
        parse_overrides(["no_equals_sign"])


def test_load_config_applies_overrides(root):
    cfg = load_config(root / "configs/train/base.yaml", TrainConfig,
                      {"lora.r": 8, "lora.alpha": 16, "run_name": "t"})
    assert (cfg.lora.r, cfg.lora.alpha, cfg.run_name) == (8, 16, "t")
    assert cfg.run_dir.as_posix().endswith("outputs/runs/t")


def test_unknown_keys_are_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("run_name: x\ntraining:\n  learnig_rate: 0.1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(p, TrainConfig)


def test_save_steps_must_align_with_eval_steps():
    with pytest.raises(ValidationError):
        TrainingParams(eval_steps=20, save_steps=30)


def test_split_ratios_must_sum_to_one():
    with pytest.raises(ValidationError):
        DataConfig(split_ratios=(0.8, 0.1, 0.2))


@pytest.mark.parametrize(
    ("path", "model"),
    [("configs/data.yaml", DataConfig), ("configs/train/base.yaml", TrainConfig),
     ("configs/train/smoke.yaml", TrainConfig), ("configs/sweep.yaml", SweepConfig),
     ("configs/eval.yaml", EvalConfig), ("configs/deploy.yaml", DeployConfig)],
)
def test_shipped_configs_validate(root, path, model):
    load_config(root / path, model)


def test_every_sweep_run_produces_a_valid_train_config(root):
    sweep = load_config(root / "configs/sweep.yaml", SweepConfig)
    names = set()
    for run in sweep.runs:
        cfg = load_config(root / sweep.base_config, TrainConfig, {"run_name": run.name, **run.overrides})
        names.add(cfg.run_name)
        assert cfg.lora.alpha == 2 * cfg.lora.r  # the sweep keeps alpha = 2 x rank
    assert len(names) == len(sweep.runs) >= 3
