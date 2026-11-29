import json

import httpx
import pytest

from event_llm.scoring import OpenAICompatibleScorer


@pytest.fixture(autouse=True)
def clear_scorer_environment(monkeypatch):
    for name in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_BASE_URL", "EVENT_LLM_SCORER_MODEL"):
        monkeypatch.delenv(name, raising=False)


def test_gemini_defaults_and_key_precedence(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    scorer = OpenAICompatibleScorer()
    scorer.client.close()

    def handle(request):
        assert str(request.url) == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        assert request.headers["Authorization"] == "Bearer gemini-test-key"
        assert json.loads(request.content)["model"] == "gemini-4-carbon"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"score": 4, "reason": "mostly correct"}'}}],
        })

    scorer.client = httpx.Client(transport=httpx.MockTransport(handle))
    try:
        assert scorer.score("question", "reference", "prediction") == {
            "score": 4, "reason": "mostly correct",
        }
    finally:
        scorer.close()


@pytest.mark.parametrize("content", [
    '```json\n{\n  "score": 1,\n  "reason": "incorrect"\n}\n```',
    '  ```JSON\r\n{"score": 1, "reason": "incorrect"}\r\n```  ',
    '```\n{"score": 1, "reason": "incorrect"}\n```',
])
def test_score_accepts_fenced_json(content):
    scorer = OpenAICompatibleScorer(base_url="https://example.com/v1", model="test", api_key="test")
    scorer.client.close()
    scorer.client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={
            "choices": [{"message": {"content": content}}],
        })
    ))
    try:
        assert scorer.score("q", "r", "p") == {"score": 1, "reason": "incorrect"}
    finally:
        scorer.close()


@pytest.mark.parametrize("content", [
    '```json\n{"score": 1, "reason": "incorrect"}',
    '```json\n{"score": 1, "reason": "incorrect"}\n```\nextra text',
    '```json\n{"score": 6, "reason": "incorrect"}\n```',
])
def test_score_rejects_malformed_or_invalid_fenced_json(content):
    scorer = OpenAICompatibleScorer(base_url="https://example.com/v1", model="test", api_key="test")
    scorer.client.close()
    scorer.client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={
            "choices": [{"message": {"content": content}}],
        })
    ))
    try:
        with pytest.raises(ValueError):
            scorer.score("q", "r", "p")
    finally:
        scorer.close()


def test_google_key_selects_gemini_and_takes_precedence(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "google-test-key")
    scorer = OpenAICompatibleScorer()
    try:
        assert scorer.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"
        assert scorer.model == "gemini-4-carbon"
        assert scorer.api_key == "google-test-key"
    finally:
        scorer.close()

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    scorer = OpenAICompatibleScorer()
    try:
        assert scorer.api_key == "google-test-key"
    finally:
        scorer.close()

    scorer = OpenAICompatibleScorer(api_key="explicit-test-key")
    try:
        assert scorer.api_key == "explicit-test-key"
    finally:
        scorer.close()


def test_google_key_is_not_used_for_other_endpoints(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "google-test-key")
    with pytest.raises(ValueError, match="API_KEY"):
        OpenAICompatibleScorer(model="other-model", base_url="https://example.com/v1")


def test_other_endpoint_uses_its_key_and_explicit_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    with pytest.raises(ValueError, match="EVENT_LLM_SCORER_MODEL"):
        OpenAICompatibleScorer()
    monkeypatch.setenv("EVENT_LLM_SCORER_MODEL", "environment-model")
    scorer = OpenAICompatibleScorer(model="explicit-model")
    try:
        assert scorer.base_url == "https://api.openai.com/v1"
        assert scorer.model == "explicit-model"
        assert scorer.api_key == "openai-test-key"
    finally:
        scorer.close()


def test_openai_key_alone_keeps_existing_openai_endpoint(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    monkeypatch.setenv("EVENT_LLM_SCORER_MODEL", "openai-model")
    scorer = OpenAICompatibleScorer()
    try:
        assert scorer.base_url == "https://api.openai.com/v1"
    finally:
        scorer.close()
