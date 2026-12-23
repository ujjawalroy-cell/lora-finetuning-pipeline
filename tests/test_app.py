"""The A/B server, with the inference backend replaced by a fake."""

import pytest
from fastapi.testclient import TestClient

from lora_pipeline.llm_client import ChatResult
from lora_pipeline.serving import app as app_module


@pytest.fixture
def client(monkeypatch, root):
    monkeypatch.chdir(root)
    monkeypatch.setenv("AB_BASE_MODEL", "fake-base")
    monkeypatch.setenv("AB_FINETUNED_MODEL", "fake-ft")
    seen = []

    async def fake_chat(client, base_url, model, messages, **kwargs):
        seen.append((model, messages))
        text = "Authorizations" if model == "fake-base" else "Authority"
        return ChatResult(text=text, latency_s=0.01, prompt_tokens=300, completion_tokens=3)

    monkeypatch.setattr(app_module, "chat", fake_chat)
    with TestClient(app_module.app) as c:
        c.seen = seen
        yield c


def test_healthz_reports_env_overrides(client):
    body = client.get("/healthz").json()
    assert body["models"] == {"base": "fake-base", "finetuned": "fake-ft"}


def test_compare_sends_identical_prompts_and_scores(client):
    r = client.post("/v1/compare", json={"clause": "The Seller has full power and authority...", "gold_label": "Authority"})
    assert r.status_code == 200
    body = r.json()
    assert body["base"]["label"] == "Authorizations" and body["base"]["correct"] is False
    assert body["finetuned"]["label"] == "Authority" and body["finetuned"]["correct"] is True
    assert body["agree"] is False
    (m1, msgs1), (m2, msgs2) = client.seen
    assert {m1, m2} == {"fake-base", "fake-ft"}
    assert msgs1 == msgs2  # the A/B is fair only if both models get the same prompt


def test_compare_rejects_unknown_gold_label(client):
    r = client.post("/v1/compare", json={"clause": "x", "gold_label": "Not A Category"})
    assert r.status_code == 422


def test_classify_and_taxonomy(client):
    assert client.post("/v1/classify", json={"clause": "x", "variant": "base"}).json()["label"] == "Authorizations"
    assert len(client.get("/v1/taxonomy").json()) == 40


def test_demo_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Compare" in r.text
