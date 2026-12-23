"""Packaging the adapter: files, checksums, and the two Ollama Modelfiles."""

import json

from lora_pipeline.config import ExportConfig
from lora_pipeline.serving.export import TRAINING_TEMPLATE, export_adapter
from lora_pipeline.task import Taxonomy, build_system_prompt
from lora_pipeline.utils import sha256_file


def test_export_writes_adapter_manifest_and_modelfiles(tmp_path, root):
    run = tmp_path / "outputs" / "runs" / "demo"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_config.json").write_text(json.dumps(
        {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": ["q_proj", "v_proj"],
         "bias": "none", "base_model_name_or_path": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"}))
    (run / "adapter" / "adapter_model.safetensors").write_bytes(b"\x00" * 1024)
    (run / "metrics.json").write_text(json.dumps({"val_accuracy": 0.9, "val_macro_f1": 0.9, "eval_loss": 0.1, "best_step": 60}))
    best = tmp_path / "best_run.json"
    best.write_text(json.dumps({"run_name": "demo", "adapter_dir": (run / "adapter").as_posix()}))

    cfg = ExportConfig(best_run_file=best, export_dir=tmp_path / "artifacts" / "x",
                       taxonomy_path=root / "configs" / "taxonomy.yaml")
    manifest = export_adapter(cfg)

    out = cfg.export_dir
    assert manifest["lora"]["r"] == 16
    assert manifest["files"][1]["sha256"] == sha256_file(out / "adapter" / "adapter_model.safetensors")

    ft = (out / "Modelfile").read_text(encoding="utf-8")
    base = (out / "Modelfile.base").read_text(encoding="utf-8")
    system = build_system_prompt(Taxonomy.load(cfg.taxonomy_path))
    assert "FROM llama3.1:8b" in ft and "ADAPTER ./adapter" in ft
    assert "ADAPTER" not in base  # the control differs only by the adapter
    assert ft.replace("ADAPTER ./adapter\n", "").splitlines()[1:] == base.splitlines()[1:]
    for text in (ft, base):
        assert TRAINING_TEMPLATE in text
        assert f'SYSTEM """{system}"""' in text
    assert (out / "README.md").exists() and (out / "manifest.json").exists()


def test_training_template_reproduces_the_hf_preamble():
    # The two lines Ollama's default llama3.1 template leaves out.
    assert "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n" in TRAINING_TEMPLATE
    assert TRAINING_TEMPLATE.startswith("<|start_header_id|>system<|end_header_id|>\n\n")
