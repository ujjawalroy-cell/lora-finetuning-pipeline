from pathlib import Path

import pytest

from lora_pipeline.task import Taxonomy

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def taxonomy() -> Taxonomy:
    return Taxonomy.load(ROOT / "configs" / "taxonomy.yaml")


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT
