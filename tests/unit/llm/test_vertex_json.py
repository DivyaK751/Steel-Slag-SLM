from types import SimpleNamespace
from typing import Any

import pytest

from steel_slag_slm.llm.vertex_json import VertexJsonModel


class FakeModels:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        usage = SimpleNamespace(
            prompt_token_count=100,
            cached_content_token_count=0,
            candidates_token_count=20,
            thoughts_token_count=5,
        )
        return SimpleNamespace(text=self.text, usage_metadata=usage)


def _model(text: str) -> tuple[VertexJsonModel, FakeModels]:
    models = FakeModels(text)
    return VertexJsonModel("gemini-x", "low", SimpleNamespace(models=models)), models  # type: ignore[arg-type]


def test_answer_is_parsed_and_tokens_are_counted() -> None:
    model, models = _model('{"message_type": "question"}')

    answer = model.complete_json("system", "user", {"type": "object"})
    model.complete_json("system", "user", {"type": "object"})

    assert answer == {"message_type": "question"}
    assert models.calls[0]["config"].response_json_schema == {"type": "object"}
    assert (model.usage.input_tokens, model.usage.output_tokens) == (200, 50)


def test_an_answer_that_is_not_an_object_is_an_error() -> None:
    model, _ = _model("[1, 2]")

    with pytest.raises(ValueError, match="not an object"):
        model.complete_json("system", "user", {"type": "object"})


def test_a_text_answer_is_returned_without_json() -> None:
    model, models = _model("  The answer [P1].\n")

    answer = model.complete_text("system", "user", temperature=0.2)

    assert answer == "The answer [P1]."
    assert models.calls[0]["config"].temperature == 0.2
    assert model.usage.input_tokens == 100


def test_an_empty_text_answer_is_an_error() -> None:
    model, _ = _model("")

    with pytest.raises(ValueError, match="empty"):
        model.complete_text("system", "user")
