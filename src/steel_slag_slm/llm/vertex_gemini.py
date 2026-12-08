"""Gemini on Vertex AI as the chat's reader or answer model, for models the gateway doesn't serve.

It makes the same two calls as GatewayClient (complete_json for the reader, stream_text for
the answer writer), so either can be plugged in. Billed to the project and region in .env.
"""

import json
from collections.abc import Iterator
from typing import Any

from google import genai
from google.genai import types

from steel_slag_slm.config import GcpSettings
from steel_slag_slm.llm.gateway import ReplyPiece

# Preview models have small per-minute quotas: back off long enough for them to refill
_RETRY = types.HttpRetryOptions(attempts=6, initial_delay=10.0, max_delay=60.0)


class VertexGemini:
    """One Gemini model on Vertex AI."""

    def __init__(self, gcp: GcpSettings, model: str, client: genai.Client | None = None) -> None:
        self.model = model
        self._client = client or genai.Client(
            vertexai=True,
            project=gcp.project,
            location=gcp.location,
            http_options=types.HttpOptions(retry_options=_RETRY),
        )

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Return the model's answer, constrained to the schema, as a parsed JSON object.

        Raises:
            ValueError: If the model answers with something that is not a JSON object.
        """
        response = self._client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0,  # the same message gives the same answer
                response_mime_type="application/json",
                response_json_schema=schema,
            ),
        )
        try:
            answer = json.loads(response.text or "")
        except json.JSONDecodeError as error:
            raise ValueError(f"{self.model} did not answer with JSON") from error
        if not isinstance(answer, dict):
            raise ValueError(f"{self.model} answered with {type(answer).__name__}, not an object")
        return answer

    def stream_text(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[ReplyPiece]:
        """Yield the reply piece by piece; Gemini's own reasoning is not returned."""
        stream = self._client.models.generate_content_stream(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        for chunk in stream:
            if chunk.text:
                yield ReplyPiece(chunk.text)
