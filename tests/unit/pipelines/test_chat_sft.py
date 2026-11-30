from steel_slag_slm.llm.prompts import load_prompt
from steel_slag_slm.pipelines.chat_sft import chat_messages, read_passages


def test_question_without_passages_is_sent_as_it_is() -> None:
    prompt = load_prompt("sft_answer")

    messages = chat_messages(prompt, "  What is the RO phase?  ")

    assert messages[0] == {"role": "system", "content": prompt.instruction.strip()}
    assert messages[1] == {"role": "user", "content": "What is the RO phase?"}


def test_passages_are_numbered_inside_sources_like_training(tmp_path) -> None:
    path = tmp_path / "sources.txt"
    path.write_text("First passage.\n\n\nSecond passage\nstill second.\n")

    messages = chat_messages(load_prompt("sft_answer"), "Why?", read_passages(path))

    user = messages[1]["content"]
    assert user.startswith("<sources>\n[P1] First passage.\n\n[P2] Second passage\nstill second.")
    assert user.endswith("<question>\nWhy?\n</question>")
