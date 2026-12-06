"""Gemini on Vertex AI answering with JSON or text, without the team's gateway.

Billed to GOOGLE_CLOUD_PROJECT like the other pipelines, so data-building runs can read
questions the way the chat does without a gateway key.
"""

import json
import threading
from typing import Any

from google import genai
from google.genai import types

from steel_slag_slm.schemas import TokenUsage

_RETRY_ATTEMPTS = 5  # Vertex answers 429 when a burst exceeds the per-minute quota


class VertexJsonModel:
    """A JsonModel (llm.gateway) backed by Gemini on Vertex, counting the tokens it uses.

    It also writes plain text (complete_text), e.g. fine-tuning answers.
    """

    def __init__(
        self, model: str, thinking_level: str | None = "low", client: genai.Client | None = None
    ) -> None:
        self.model = model
        # Always Vertex, billed to GOOGLE_CLOUD_PROJECT; project and location come from .env
        self._client = client or genai.Client(enterprise=True)
        self._thinking = (
            types.ThinkingConfig(thinking_level=types.ThinkingLevel(thinking_level.upper()))
            if thinking_level
            else None
        )
        self._lock = threading.Lock()
        self._usage = TokenUsage()

    @property
    def usage(self) -> TokenUsage:
        """Tokens used by every call so far."""
        with self._lock:
            return self._usage

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Return Gemini's answer, constrained to the schema, as a parsed JSON object.

        Raises:
            ValueError: If the answer is not a JSON object.
        """
        response = self._client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0,  # the same message gives the same form, as in the chat
                response_mime_type="application/json",
                response_json_schema=schema,
                thinking_config=self._thinking,
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(attempts=_RETRY_ATTEMPTS)
                ),
            ),
        )
        self._count(response.usage_metadata)
        try:
            answer = json.loads(response.text or "")
        except json.JSONDecodeError as error:
            raise ValueError(f"{self.model} did not answer with JSON") from error
        if not isinstance(answer, dict):
            raise ValueError(f"{self.model} answered with {type(answer).__name__}, not an object")
        return answer

    def complete_text(self, system: str, user: str, temperature: float = 0.0) -> str:
        """Return Gemini's plain-text answer, without its thinking.

        Raises:
            ValueError: If the answer is empty (e.g. blocked, or cut off while thinking).
        """
        response = self._client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=temperature,
                thinking_config=self._thinking,
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(attempts=_RETRY_ATTEMPTS)
                ),
            ),
        )
        self._count(response.usage_metadata)
        answer = (response.text or "").strip()
        if not answer:
            raise ValueError(f"{self.model} gave an empty answer")
        return answer

    def _count(self, metadata: types.GenerateContentResponseUsageMetadata | None) -> None:
        if metadata is None:
            return
        with self._lock:
            self._usage = TokenUsage(
                input_tokens=self._usage.input_tokens + (metadata.prompt_token_count or 0),
                cached_tokens=self._usage.cached_tokens
                + (metadata.cached_content_token_count or 0),
                # Thinking is billed as output
                output_tokens=self._usage.output_tokens
                + (metadata.candidates_token_count or 0)
                + (metadata.thoughts_token_count or 0),
            )
