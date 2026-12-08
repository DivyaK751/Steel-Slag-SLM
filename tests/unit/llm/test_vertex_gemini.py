from types import SimpleNamespace
from typing import Any

import pytest

from steel_slag_slm.config import GcpSettings
from steel_slag_slm.llm.vertex_gemini import VertexGemini

GCP = GcpSettings(project="p", location="global")


class _FakeModels:
    def __init__(self, text: str = "", chunks: tuple[str | None, ...] = ()) -> None:
        self.text = text
        self.chunks = chunks
        self.configs: list[Any] = []

    def generate_content(self, model: str, contents: str, config: Any) -> SimpleNamespace:
        self.configs.append(config)
        return SimpleNamespace(text=self.text)

    def generate_content_stream(self, model: str, contents: str, config: Any) -> list[Any]:
        self.configs.append(config)
        return [SimpleNamespace(text=chunk) for chunk in self.chunks]


def _gemini(models: _FakeModels) -> VertexGemini:
    return VertexGemini(GCP, "gemini-x", client=SimpleNamespace(models=models))  # type: ignore[arg-type]


def test_complete_json_asks_for_the_schema_and_parses_the_object() -> None:
    models = _FakeModels(text='{"message_type": "question"}')
    schema = {"type": "object"}

    answer = _gemini(models).complete_json("system", "user", schema)

    assert answer == {"message_type": "question"}
    config = models.configs[0]
    assert config.response_json_schema == schema and config.system_instruction == "system"


@pytest.mark.parametrize("text", ["not json", "[1, 2]"])
def test_complete_json_rejects_anything_but_an_object(text: str) -> None:
    with pytest.raises(ValueError, match="gemini-x"):
        _gemini(_FakeModels(text=text)).complete_json("system", "user", {})


def test_stream_text_yields_each_text_chunk() -> None:
    models = _FakeModels(chunks=("Steel ", None, "slag."))

    pieces = list(_gemini(models).stream_text("system", "user", temperature=0.2))

    assert [piece.text for piece in pieces] == ["Steel ", "slag."]
    assert not any(piece.is_thinking for piece in pieces)
    assert models.configs[0].temperature == 0.2
