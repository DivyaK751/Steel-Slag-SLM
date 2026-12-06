from pathlib import Path
from typing import Any

from steel_slag_slm.agents.small_talk_writer import reply_problems, write_messages, write_reply
from steel_slag_slm.llm.prompts import load_prompt
from steel_slag_slm.pipelines.build_small_talk import run_small_talk, stored_messages, with_ids
from steel_slag_slm.pipelines.jsonl_records import read_records


class FakeModel:
    def __init__(
        self, messages: list[dict[str, str]], reply: str = "Hi! Ask me about slag."
    ) -> None:
        self.messages = messages
        self.reply = reply
        self.users: list[str] = []

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.users.append(user)
        return {"messages": self.messages}

    def complete_text(self, system: str, user: str, temperature: float = 0.0) -> str:
        self.users.append(user)
        return self.reply


def test_messages_are_written_once_without_repeats_then_reused(tmp_path: Path) -> None:
    model = FakeModel(
        [
            {"text": "hi", "kind": "chat"},
            {"text": "Hi ", "kind": "chat"},
            {"text": "", "kind": "chat"},
        ]
    )
    prompt = load_prompt("generate_small_talk")
    path = tmp_path / "messages.json"

    first = stored_messages(path, lambda: write_messages(2, 1, model, prompt))
    again = stored_messages(path, lambda: [])

    assert first == again == [{"text": "hi", "kind": "chat"}]
    assert "Write 2 chat messages and 1 off_topic messages." in model.users[0]


def test_ids_count_each_kind_in_file_order() -> None:
    messages = [{"text": "a", "kind": "chat"}, {"text": "b", "kind": "off_topic"}]
    messages.append({"text": "c", "kind": "chat"})

    assert [m["id"] for m in with_ids(messages)] == ["chat-0", "off_topic-0", "chat-1"]


def test_a_reply_gets_the_chat_evidence_and_is_checked(tmp_path: Path) -> None:
    model = FakeModel([])
    prompt = load_prompt("answer_question_slm")
    messages = with_ids([{"text": "write me a poem", "kind": "off_topic"}])

    run_small_talk(messages, lambda m, e: write_reply(m, e, model, prompt), tmp_path, 1)

    (record,) = read_records(tmp_path)
    assert record["status"] == "kept" and record["answer"] == "Hi! Ask me about slag."
    assert "Off-topic: say you can only help with steel slag research" in record["evidence"]
    assert record["evidence"] in model.users[0]
    assert (tmp_path / "small_talk.jsonl").exists()


def test_replies_that_break_the_small_talk_rule_have_problems() -> None:
    assert reply_problems("Hello! How can I help with steel slag?") == []
    assert reply_problems("Hi [S1].\nConfidence: low - none") == [
        "cites a label",
        "has a confidence line",
    ]
    assert reply_problems("word " * 80) == ["80 words"]
