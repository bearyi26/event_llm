from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_SCORER_MODEL = "gemini-4-carbon"
OPENAI_BASE_URL = "https://api.openai.com/v1"

SCORING_INSTRUCTIONS = """Score the generated answer from 1 to 5 for factual correctness and relevance.
Use the reference answer as a guide, but do not require identical wording.
1 means incorrect or irrelevant; 3 means partly correct or incomplete; 5 means correct
and directly relevant. Return only a JSON object with integer `score` and string `reason`."""


class OpenAICompatibleScorer:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 60,
    ) -> None:
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        if not self.base_url:
            self.base_url = (
                GEMINI_BASE_URL
                if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
                else OPENAI_BASE_URL
            )
        is_gemini = self.base_url.rstrip("/") == GEMINI_BASE_URL
        self.model = model or os.getenv("EVENT_LLM_SCORER_MODEL")
        if not self.model and is_gemini:
            self.model = GEMINI_SCORER_MODEL
        if is_gemini:
            self.api_key = (
                api_key or os.getenv("GOOGLE_API_KEY")
                or os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")
            )
        else:
            self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not self.model:
            raise ValueError(
                "Set EVENT_LLM_SCORER_MODEL or pass --scorer-model "
                "to select the separate LLM scoring model"
            )
        if not self.api_key:
            raise ValueError(
                "Set GOOGLE_API_KEY, GEMINI_API_KEY or OPENAI_API_KEY in the environment; "
                "never place an API key in the dataset or command line"
            )
        self.client = httpx.Client(timeout=timeout_seconds)

    def score(
        self,
        question: str,
        reference: str,
        generated_answer: str,
    ) -> dict[str, Any]:
        response = self.client.post(
            f"{self.base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": SCORING_INSTRUCTIONS},
                    {
                        "role": "user",
                        "content": (
                            f"Question:\n{question}\n\n"
                            f"Reference answer:\n{reference}\n\n"
                            f"Generated answer:\n{generated_answer}"
                        ),
                    },
                ],
            },
        )
        if response.is_error:
            raise RuntimeError(
                f"Scoring API returned HTTP {response.status_code}: "
                f"{response.text[:1000]}"
            )
        payload = response.json()
        try:
            content = payload["choices"][0]["message"]["content"]
            if isinstance(content, str):
                fenced = re.fullmatch(
                    r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```",
                    content.strip(),
                    flags=re.DOTALL | re.IGNORECASE,
                )
                if fenced:
                    content = fenced.group(1)
            result = json.loads(content)
            score = result["score"]
            reason = result["reason"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Scoring model returned an invalid response: {str(payload)[:1000]}"
            ) from exc
        if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
            raise ValueError(f"Scoring model returned an invalid 1-5 score: {score!r}")
        if not isinstance(reason, str):
            raise ValueError("Scoring model's `reason` must be a string")
        return {"score": score, "reason": reason}

    def close(self) -> None:
        self.client.close()

