"""Typed configuration for every stage of the pipeline.

Each command reads one YAML file and validates it into one of the Pydantic models below.
Validation up front means a typo such as `learnig_rate:` fails immediately, instead of
being silently ignored and costing you a 30-minute training run.

Reproducibility rule: a run is fully described by its YAML file plus the `--set`
overrides given on the command line. The training command writes the *resolved*
config (file + overrides) next to its outputs, so any run can be repeated with
`lora-pipeline train --config outputs/runs/<run>/config.yaml`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

T = TypeVar("T", bound=BaseModel)


class Strict(BaseModel):
    """Base model that rejects unknown keys (catches typos in YAML)."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())


# --------------------------------------------------------------------------- data


class DataConfig(Strict):
    taxonomy_path: Path = Path("configs/taxonomy.yaml")
    raw_dir: Path = Path("data/raw")
    out_dir: Path = Path("data/processed")
    # LEDGAR (LexGLUE) is published as parquet on the Hugging Face Hub.
    parquet_urls: dict[str, str] = Field(
        default_factory=lambda: {
            split: f"https://huggingface.co/api/datasets/coastalcph/lex_glue/parquet/ledgar/{split}/0.parquet"
            for split in ("train", "validation", "test")
        }
    )
    source_splits: list[str] = ["train"]  # which LEDGAR splits we sample candidates from
    examples_per_label: int = 85  # 23 labels x 85 = 1,955 examples before de-duplication
    candidate_pool_per_label: int = 600  # how many raw candidates we look at per label
    min_words: int = 15  # drop fragments
    max_words: int = 250  # drop very long clauses (keeps sequences short for training)
    dedupe_threshold: float = 0.85  # TF-IDF cosine at/above which two clauses are near-duplicates
    split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    seed: int = 42

    @model_validator(mode="after")
    def _check_ratios(self) -> DataConfig:
        if abs(sum(self.split_ratios) - 1.0) > 1e-6:
            raise ValueError("split_ratios must sum to 1")
        return self


# --------------------------------------------------------------------------- training


class ModelConfig(Strict):
    # An ungated mirror of meta-llama/Llama-3.1-8B-Instruct, already quantised to 4-bit
    # NF4 with bitsandbytes (5.7 GB download instead of 16 GB). Any causal LM works here.
    base_model: str = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
    load_in_4bit: bool = True  # QLoRA: frozen base weights stored in 4-bit
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True
    compute_dtype: Literal["bfloat16", "float16"] = "bfloat16"
    attn_implementation: str = "sdpa"
    gradient_checkpointing: bool = True


class LoraParams(Strict):
    r: int = 16  # rank of the update matrices
    alpha: int = 32  # scaling; the update is multiplied by alpha / r
    dropout: float = 0.05
    target_modules: list[str] = ["q_proj", "v_proj"]
    bias: Literal["none", "all", "lora_only"] = "none"


class TrainingParams(Strict):
    num_train_epochs: float = 3
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4  # effective batch = 4 x 4 = 16
    per_device_eval_batch_size: int = 8
    weight_decay: float = 0.0
    max_grad_norm: float = 0.3  # the value used in the QLoRA paper
    optim: str = "paged_adamw_8bit"
    max_length: int = 1024  # tokens; longer examples are truncated (none are, see data stats)
    eval_steps: int = 20
    save_steps: int = 20  # must be a multiple of eval_steps (needed to keep the best checkpoint)
    logging_steps: int = 5
    save_total_limit: int = 2
    early_stopping_patience: int = 3  # evaluations without improvement before stopping
    early_stopping_threshold: float = 0.0
    # Hard cap on PyTorch's share of GPU memory. On Windows the driver lets CUDA spill
    # into system RAM when VRAM runs out; training keeps running but ~6x slower. With a
    # cap, the allocator frees its cache and reuses blocks instead, or fails loudly.
    gpu_memory_fraction: float = 0.9
    max_steps: int = -1  # >0 overrides epochs (used by the smoke test)
    max_train_samples: int | None = None  # subsample for quick experiments
    max_eval_samples: int | None = None

    @model_validator(mode="after")
    def _check_steps(self) -> TrainingParams:
        if self.save_steps % self.eval_steps != 0:
            raise ValueError("save_steps must be a multiple of eval_steps")
        return self


class TrackingConfig(Strict):
    backend: Literal["mlflow", "wandb", "none"] = "mlflow"
    experiment: str = "ledgar-clause-lora"
    mlflow_tracking_uri: str = "sqlite:///mlruns/mlflow.db"
    mlflow_artifact_location: str = "mlruns/artifacts"
    wandb_project: str = "ledgar-clause-lora"
    wandb_entity: str | None = None


class PostTrainEval(Strict):
    """Generation-based validation accuracy computed after training.

    eval_loss tells us when to stop training; task accuracy is what we actually
    care about, so the sweep compares configurations on this instead.
    """

    enabled: bool = True
    batch_size: int = 16
    max_new_tokens: int = 24
    max_samples: int | None = None


class TrainConfig(Strict):
    run_name: str
    seed: int = 42
    output_root: Path = Path("outputs/runs")
    taxonomy_path: Path = Path("configs/taxonomy.yaml")
    train_file: Path = Path("data/processed/train.jsonl")
    val_file: Path = Path("data/processed/val.jsonl")
    model: ModelConfig = ModelConfig()
    lora: LoraParams = LoraParams()
    training: TrainingParams = TrainingParams()
    tracking: TrackingConfig = TrackingConfig()
    post_train_eval: PostTrainEval = PostTrainEval()

    @property
    def run_dir(self) -> Path:
        return self.output_root / self.run_name


class SweepRun(Strict):
    name: str
    overrides: dict[str, Any] = {}


class SweepConfig(Strict):
    base_config: Path
    selection_metric: str = "val_accuracy"  # what picks the winner (never a test metric)
    tie_breaker: str = "eval_loss"  # lower is better
    runs: list[SweepRun]
    results_dir: Path = Path("reports/sweep")


# --------------------------------------------------------------------------- evaluation


class HFBackendConfig(Strict):
    base_model: str = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
    load_in_4bit: bool = True  # must match training for a like-for-like comparison
    compute_dtype: Literal["bfloat16", "float16"] = "bfloat16"
    batch_size: int = 16
    max_batch_tokens: int = 12_000  # batch size x longest prompt; shrinks batches of 5-shot prompts
    max_new_tokens: int = 24
    gpu_memory_fraction: float = 0.9  # same guard against spilling into system RAM as in training


class OpenAIBackendConfig(Strict):
    """Any OpenAI-compatible server: Ollama (`/v1`), vLLM, or OpenAI itself."""

    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"  # Ollama ignores it; vLLM/OpenAI need a real one
    concurrency: int = 4
    max_tokens: int = 24
    timeout_s: float = 120.0


class SystemSpec(Strict):
    """One model + prompting strategy to evaluate."""

    name: str
    adapter: str | None = None  # None = base model; "best" = sweep winner; or a path
    served_model: str | None = None  # model name when backend == "openai"
    prompt: Literal["zero_shot", "knn_few_shot"] = "zero_shot"
    k: int = 5  # demonstrations for knn_few_shot


class JudgeConfig(Strict):
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    model: str = "gemma4:26b"  # a different model family from the one being judged
    reasoning_effort: str | None = "none"  # thinking off: faster, and the rubric asks for reasons anyway
    system_a: str = "base_zero_shot"
    system_b: str = "finetuned"
    datasets: list[str] = ["test", "challenge"]
    max_examples_per_dataset: int | None = None
    calibration_file: Path = Path("data/processed/val.jsonl")
    calibration_examples: int = 40
    concurrency: int = 2
    temperature: float = 0.0
    timeout_s: float = 300.0
    seed: int = 7


class ForgettingGroup(Strict):
    name: str
    tasks: list[str]
    limit: int | None = None  # examples per task (None = full task)
    apply_chat_template: bool = False
    num_fewshot: int | None = None
    max_gen_toks: int | None = None


class ForgettingConfig(Strict):
    base_model: str = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
    load_in_4bit: bool = True
    adapter: str = "best"
    batch_size: int = 8
    groups: list[ForgettingGroup]
    output_dir: Path = Path("reports/forgetting")
    significant_drop: float = 0.02  # absolute drop we would call "real" forgetting


class EvalConfig(Strict):
    taxonomy_path: Path = Path("configs/taxonomy.yaml")
    train_file: Path = Path("data/processed/train.jsonl")  # retrieval pool for knn_few_shot
    datasets: dict[str, Path] = {
        "test": Path("data/processed/test.jsonl"),
        "challenge": Path("data/benchmark/challenge.jsonl"),
    }
    output_dir: Path = Path("reports/eval")
    best_run_file: Path = Path("outputs/best_run.json")
    backend: Literal["hf", "openai"] = "hf"
    hf: HFBackendConfig = HFBackendConfig()
    openai: OpenAIBackendConfig = OpenAIBackendConfig()
    systems: list[SystemSpec]
    comparisons: list[tuple[str, str]] = [("base_zero_shot", "finetuned")]
    bootstrap_samples: int = 2000
    seed: int = 1234
    judge: JudgeConfig = JudgeConfig()
    forgetting: ForgettingConfig | None = None


# --------------------------------------------------------------------------- deployment


class ExportConfig(Strict):
    adapter: str = "best"
    best_run_file: Path = Path("outputs/best_run.json")
    export_dir: Path = Path("artifacts/ledgar-clause-lora")
    ollama_base: str = "llama3.1:8b"  # same weights as the training base (Llama 3.1 8B Instruct)
    ollama_model: str = "ledgar-clause"  # base + adapter
    ollama_base_alias: str = "ledgar-base"  # base only, same template + system prompt (the A/B control)
    match_training_template: bool = True  # reproduce the HF chat template used in training
    taxonomy_path: Path = Path("configs/taxonomy.yaml")


class ServeConfig(Strict):
    backend_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    base_model: str = "ledgar-base"
    finetuned_model: str = "ledgar-clause"
    taxonomy_path: Path = Path("configs/taxonomy.yaml")
    eval_summary: Path = Path("reports/eval/summary.json")
    max_tokens: int = 24
    timeout_s: float = 120.0


class BenchConfig(Strict):
    backend_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    models: list[str] = ["ledgar-base", "ledgar-clause"]
    concurrency_levels: list[int] = [1, 2, 4, 8]
    requests_per_level: int = 24
    workloads: list[Literal["classify", "generate"]] = ["classify", "generate"]
    generate_max_tokens: int = 200
    p95_slo_s: float = 10.0  # "max concurrency" = highest level that meets this with no errors
    sample_file: Path = Path("data/processed/test.jsonl")
    taxonomy_path: Path = Path("configs/taxonomy.yaml")
    output_dir: Path = Path("reports/serving")


class HFServeConfig(Strict):
    """The built-in multi-LoRA server (`lora-pipeline hf-serve`)."""

    base_model: str = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
    adapter: str = "best"
    best_run_file: Path = Path("outputs/best_run.json")
    base_name: str = "ledgar-base"  # model name that gets the adapter switched off
    finetuned_name: str = "ledgar-clause"  # model name that gets the adapter
    host: str = "127.0.0.1"
    port: int = 8001


class DeployConfig(Strict):
    export: ExportConfig = ExportConfig()
    hf_serve: HFServeConfig = HFServeConfig()
    serve: ServeConfig = ServeConfig()
    bench: BenchConfig = BenchConfig()


# --------------------------------------------------------------------------- loading


def _set_dotted(data: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = data
    for k in keys[:-1]:
        node = node.setdefault(k, {})
        if not isinstance(node, dict):
            raise ValueError(f"cannot set {dotted!r}: {k!r} is not a mapping")
    node[keys[-1]] = value


def parse_overrides(pairs: list[str] | None) -> dict[str, Any]:
    """Turn ["lora.r=8", "training.learning_rate=1e-4"] into {"lora.r": 8, ...}.

    Values are parsed as YAML, so numbers, booleans and lists work as expected.
    """
    out: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"override {pair!r} must look like key=value")
        key, raw = pair.split("=", 1)
        value = yaml.safe_load(raw)
        # YAML 1.1 reads "1e-4" as a string; coerce scientific notation to float.
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                pass
        out[key.strip()] = value
    return out


def load_config(path: str | Path, model: type[T], overrides: dict[str, Any] | None = None) -> T:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for dotted, value in (overrides or {}).items():
        _set_dotted(data, dotted, value)
    return model.model_validate(data)


def dump_config(cfg: BaseModel, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
