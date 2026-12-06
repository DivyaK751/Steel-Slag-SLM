"""Gemini's small-talk and off-topic messages, and the chat's short replies to them, as
fine-tuning examples (the model must not answer "hi" with a cited essay)."""

import re
from typing import Any

from steel_slag_slm.agents.training_answer import TextWriter
from steel_slag_slm.llm.gateway import JsonModel
from steel_slag_slm.llm.prompts import PromptTemplate

MESSAGE_KINDS = ["chat", "off_topic"]
MESSAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "messages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "kind": {"type": "string", "enum": MESSAGE_KINDS},
                },
                "required": ["text", "kind"],
            },
        }
    },
    "required": ["messages"],
}
_LABEL = re.compile(r"\[[SP]\d+")
_MAX_WORDS = 60  # "one or two sentences", with room for a long one


def write_messages(
    chat: int, off_topic: int, model: JsonModel, prompt: PromptTemplate
) -> list[dict[str, str]]:
    """About chat small-talk and off_topic messages, without repeats."""
    reply = model.complete_json(
        prompt.instruction, prompt.render_input(chat=chat, off_topic=off_topic), MESSAGE_SCHEMA
    )
    seen: set[str] = set()
    messages = []
    for message in reply.get("messages", []):
        text = message.get("text", "").strip()
        if text and text.lower() not in seen and message.get("kind") in MESSAGE_KINDS:
            seen.add(text.lower())
            messages.append({"text": text, "kind": message["kind"]})
    return messages


def write_reply(
    message: str,
    evidence: str,
    writer: TextWriter,
    prompt: PromptTemplate,
    temperature: float = 0.0,
) -> str:
    """The reply written with the fine-tuned model's own prompt, as the chat would ask it."""
    user = prompt.render_input(question=message.strip(), evidence=evidence.strip())
    return writer.complete_text(prompt.instruction, user, temperature).strip()


def reply_problems(reply: str) -> list[str]:
    """What breaks the prompt's small-talk rule: one or two sentences, no citations and no
    confidence line."""
    problems = []
    if _LABEL.search(reply):
        problems.append("cites a label")
    if "confidence:" in reply.lower():
        problems.append("has a confidence line")
    if not 0 < len(reply.split()) <= _MAX_WORDS:
        problems.append(f"{len(reply.split())} words")
    return problems
