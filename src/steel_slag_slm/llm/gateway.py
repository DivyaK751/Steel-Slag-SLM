"""Call any chat-time model through the team's LiteLLM gateway (see docs/adr/005).

The gateway speaks the OpenAI API, so the OpenAI SDK is pointed at its URL. A GatewayClient is
bound to one model, so it can stand in wherever a JsonModel (complete_json) is expected. A
GatewayReranker scores passages with the reranker the gateway serves at /v1/rerank, and a
GatewayEncoder embeds questions with the embedding model it serves at /v1/embeddings.
"""

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import numpy as np
from openai import OpenAI, omit
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONSchema

from steel_slag_slm.config import LlmGatewaySettings

# A reasoning block some models put before their answer, and a ```json fence around it
_THINK_BLOCK = re.compile(r"^\s*<think>.*?</think>", re.DOTALL)
_CODE_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)
_THINK_OPEN, _THINK_CLOSE = "<think>", "</think>"
# The reranker reads 512 tokens; vLLM rejects a longer question + passage unless asked to cut it
RERANK_MAX_TOKENS = 512


@dataclass(frozen=True, slots=True)
class ReplyPiece:
    """One streamed piece of a reply: part of the answer, or of the model's reasoning."""

    text: str
    is_thinking: bool = False


class JsonModel(Protocol):
    """Anything that answers a prompt with a JSON object matching a schema."""

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]: ...


def _strip_reply(text: str) -> str:
    """The reply without a leading reasoning block or a code fence around it."""
    text = _THINK_BLOCK.sub("", text, count=1)
    fenced = _CODE_FENCE.match(text)
    return (fenced.group(1) if fenced else text).strip()


def _partial_tag_length(text: str, tag: str) -> int:
    """How many characters at the end of text could be the start of tag."""
    return next((k for k in range(len(tag) - 1, 0, -1) if text.endswith(tag[:k])), 0)


class _ThinkSplitter:
    """Split streamed text at inline <think>...</think> tags, which may span chunks."""

    def __init__(self) -> None:
        self._is_thinking = False
        self._pending = ""  # the end of the last chunk, which may be half a tag

    def feed(self, text: str) -> Iterator[ReplyPiece]:
        """Yield the pieces of text that are known not to be part of a tag."""
        text, self._pending = self._pending + text, ""
        while text:
            tag = _THINK_CLOSE if self._is_thinking else _THINK_OPEN
            at = text.find(tag)
            if at < 0:
                cut = len(text) - _partial_tag_length(text, tag)
                yield from self._piece(text[:cut])
                self._pending = text[cut:]
                return
            yield from self._piece(text[:at])
            self._is_thinking = not self._is_thinking
            text = text[at + len(tag) :]

    def flush(self) -> Iterator[ReplyPiece]:
        """Yield what is held back once the stream ends: it was not a tag after all."""
        yield from self._piece(self._pending)
        self._pending = ""

    def _piece(self, text: str) -> Iterator[ReplyPiece]:
        if text:
            yield ReplyPiece(text, self._is_thinking)


def connect(settings: LlmGatewaySettings) -> OpenAI:
    """An OpenAI SDK client pointed at the gateway, which several GatewayClients can share."""
    return OpenAI(
        base_url=settings.base_url,
        api_key=settings.api_key.get_secret_value(),
        timeout=settings.timeout_s,
    )


class GatewayClient:
    """One model behind the LiteLLM gateway, sent its extra request fields from config.

    With thinking on, a model that supports it is sent its thinking_request instead.
    """

    def __init__(
        self,
        settings: LlmGatewaySettings,
        model: str,
        client: OpenAI | None = None,
        thinking: bool = False,
    ) -> None:
        if model not in settings.models:
            raise ValueError(f"model {model!r} is not in llm_gateway.models in base.yaml")
        entry = settings.models[model]
        self.model = model
        self.label = entry.label
        is_thinking = thinking and entry.thinking_request is not None
        self._extra_body = (entry.thinking_request if is_thinking else entry.request) or None
        self._client = client or connect(settings)

    def _messages(self, system: str, user: str) -> list[ChatCompletionMessageParam]:
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Return the model's answer, constrained to the schema, as a parsed JSON object.

        Raises:
            ValueError: If the model answers with something that is not a JSON object.
        """
        response_format: ResponseFormatJSONSchema = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": schema},
        }
        response = self._client.chat.completions.create(
            model=self.model,
            messages=self._messages(system, user),
            response_format=response_format,
            temperature=0,  # the same message gives the same answer
            extra_body=self._extra_body,
        )
        text = _strip_reply(response.choices[0].message.content or "")
        try:
            answer = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"{self.model} did not answer with JSON") from error
        if not isinstance(answer, dict):
            raise ValueError(f"{self.model} answered with {type(answer).__name__}, not an object")
        return answer

    def ping(self, timeout_s: float) -> bool:
        """Whether the model answers a one-token request within timeout_s, with no retries."""
        try:
            self._client.with_options(timeout=timeout_s, max_retries=0).chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
                extra_body=self._extra_body,
            )
        except Exception:  # any failure (timeout, 5xx, connection refused) means not healthy
            return False
        return True

    def stream_text(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[ReplyPiece]:
        """Yield the model's reply piece by piece, as the gateway streams it.

        Reasoning comes as thinking pieces, whether the server sends it in its own field
        (vLLM with a reasoning parser) or inline in a <think> block. temperature and
        max_tokens left as None keep the model's defaults.
        """
        stream = self._client.chat.completions.create(
            model=self.model,
            messages=self._messages(system, user),
            stream=True,
            # omit leaves an unset option out of the request instead of sending null
            temperature=omit if temperature is None else temperature,
            max_tokens=omit if max_tokens is None else max_tokens,
            extra_body=self._extra_body,
        )
        splitter = _ThinkSplitter()
        for chunk in stream:
            if not chunk.choices:  # the last chunk may carry only usage
                continue
            delta = chunk.choices[0].delta
            # Not in the SDK's types: vLLM and LiteLLM add it, under either name
            reasoning = getattr(delta, "reasoning_content", None) or getattr(
                delta, "reasoning", None
            )
            if reasoning:
                yield ReplyPiece(reasoning, is_thinking=True)
            if delta.content:
                yield from splitter.feed(delta.content)
        yield from splitter.flush()


class GatewayReranker:
    """The reranker behind the gateway; scores passages for a question (higher is better).

    It is called at LiteLLM's /v1/rerank, which takes Cohere's request format.
    """

    def __init__(
        self, settings: LlmGatewaySettings, model: str, http: httpx.Client | None = None
    ) -> None:
        self.model = model
        self._url = settings.base_url.rstrip("/") + "/rerank"  # base_url ends in /v1
        self._http = http or httpx.Client(timeout=settings.timeout_s)
        self._headers = {"Authorization": f"Bearer {settings.api_key.get_secret_value()}"}

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        """Return one score per passage, in the passages' order.

        Raises:
            httpx.HTTPStatusError: If the gateway answers with an error.
            ValueError: If the reply does not score every passage.
        """
        if not passages:
            return np.zeros(0, dtype=np.float32)
        response = self._http.post(
            self._url,
            headers=self._headers,
            json={
                "model": self.model,
                "query": query,
                "documents": list(passages),
                "top_n": len(passages),
                "return_documents": False,
                "truncate_prompt_tokens": RERANK_MAX_TOKENS,  # passed on to vLLM
            },
        )
        response.raise_for_status()
        scores = np.full(len(passages), np.nan, dtype=np.float32)
        for result in response.json()["results"]:  # sorted best first; index restores order
            scores[result["index"]] = result["relevance_score"]
        if np.isnan(scores).any():
            raise ValueError(
                f"{self.model} scored {np.count_nonzero(~np.isnan(scores))} "
                f"of {len(passages)} passages"
            )
        return scores


class GatewayEncoder:
    """The embedding model behind the gateway, for questions searched against the index.

    It must serve the model the index was built with locally (rag.embeddings.Embedder), or the
    vectors are not comparable. The gateway returns unit-length vectors, so none are rescaled;
    any query prefix is the caller's to add.

    Given the dimension (e.g. the saved index's), it never asks the gateway for it, and every
    reply is checked against it instead.
    """

    def __init__(
        self,
        settings: LlmGatewaySettings,
        model: str,
        client: OpenAI | None = None,
        dimension: int | None = None,
    ):
        self.model = model
        self._client = client or connect(settings)
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        """The vectors' length; unless given, asked of the gateway once by embedding one word."""
        if self._dimension is None:
            self._dimension = int(self.encode(["dimension"]).shape[1])
        return self._dimension

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return one float32 row per text, in the texts' order.

        Raises:
            ValueError: If the reply does not hold one vector per text.
        """
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        response = self._client.embeddings.create(
            model=self.model,
            input=list(texts),
            encoding_format="float",  # the SDK would otherwise ask for base64
        )
        rows = sorted(response.data, key=lambda row: row.index)
        if [row.index for row in rows] != list(range(len(texts))):
            raise ValueError(f"{self.model} returned {len(rows)} vectors for {len(texts)} texts")
        vectors = np.asarray([row.embedding for row in rows], dtype=np.float32)
        if self._dimension is not None and vectors.shape[1] != self._dimension:
            raise ValueError(
                f"{self.model} returned {vectors.shape[1]}-dim vectors; "
                f"the index holds {self._dimension}-dim ones"
            )
        return vectors
