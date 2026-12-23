"""The experiment report must render with partial results and pick sweep panels correctly."""

from lora_pipeline.reporting.report import _factor_panels, write_report


def test_report_renders_before_any_stage_has_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no data/, outputs/ or reports/ here
    path = write_report("reports/experiment_report.md")
    text = path.read_text(encoding="utf-8")
    assert "_Run `lora-pipeline sweep`._" in text
    assert "_Run `lora-pipeline eval`._" in text
    assert "## Reproduce" in text


def _run(name, r, lr, ep):
    return {"run_name": name, "lora_r": r, "learning_rate": lr, "num_train_epochs": ep}


def test_factor_panels_one_factor_at_a_time():
    runs = [_run("base", 16, 2e-4, 1.0), _run("r8", 8, 2e-4, 1.0), _run("r32", 32, 2e-4, 1.0),
            _run("lr1", 16, 1e-4, 1.0), _run("ep3", 16, 2e-4, 3.0), _run("ep5", 16, 2e-4, 5.0)]
    panels = dict(_factor_panels(runs))
    rank = next(v for k, v in panels.items() if k.startswith("LoRA rank"))
    assert [(n, c) for n, _, c in rank] == [("r8", "orange"), ("base", "blue"), ("r32", "aqua")]
    epochs = next(v for k, v in panels.items() if k.startswith("Epochs"))
    assert [c for _, _, c in epochs] == ["blue", "orange", "aqua"]  # distinct colours, baseline blue
    lr = next(v for k, v in panels.items() if k.startswith("Learning rate"))
    assert [n for n, _, _ in lr] == ["lr1", "base"]


def test_factor_panels_skip_factors_that_were_not_swept():
    assert _factor_panels([_run("only", 16, 2e-4, 1.0)]) == []
