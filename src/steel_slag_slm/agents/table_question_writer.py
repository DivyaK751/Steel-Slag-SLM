"""Gemini's questions about one paper's extracted table values (step A of the v2 data, for
tables), each with the values that answer it."""

from typing import Any

from steel_slag_slm.llm.gateway import JsonModel
from steel_slag_slm.llm.prompts import PromptTemplate

TABLE_ANGLES = ["recall", "compare", "calculate"]
TABLE_QUESTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "angle": {"type": "string", "enum": TABLE_ANGLES},
                    "values": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["question", "angle", "values"],
            },
        }
    },
    "required": ["questions"],
}
# Step B's key-passage check reads a quote starting "Table <x> reports:" as table values:
# it holds when all of its numbers are in the evidence
_KEY_PREFIX = "Table data reports: "


def key_quote(values: list[str]) -> str:
    """The values a table question needs, as the key passage step B looks for."""
    return _KEY_PREFIX + "; ".join(value.strip() for value in values)


def write_table_questions(
    tables: str, count: int, model: JsonModel, prompt: PromptTemplate
) -> list[dict[str, Any]]:
    """Up to count questions that the tables answer, each with its angle and values."""
    reply = model.complete_json(
        prompt.instruction, prompt.render_input(count=count, tables=tables), TABLE_QUESTION_SCHEMA
    )
    return [q for q in reply.get("questions", []) if q.get("question") and q.get("values")]
