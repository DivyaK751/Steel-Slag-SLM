from pathlib import Path
from typing import Any

import pytest

from steel_slag_slm.pipelines.train_sft import answer_tokens, tokenize_by_kind
from steel_slag_slm.training.chat_tokens import (
    IGNORED,
    answer_positions,
    load_examples,
    tokenize_example,
)


class FakeTokenizer:
    """Renders chats like Qwen3 with thinking off; one token per character."""

    def apply_chat_template(
        self, conversation: list[dict[str, str]], add_generation_prompt: bool = False, **_: Any
    ) -> str:
        text = "".join(f"<{m['role']}>{m['content']}|" for m in conversation)
        if conversation[-1]["role"] == "assistant":  # the empty think block, as Qwen3 adds it
            text = (
                text[: -len(conversation[-1]["content"]) - 1]
                + "T"
                + conversation[-1]["content"]
                + "|"
            )
        return text + ("<assistant>T" if add_generation_prompt else "")

    def __call__(self, text: str, **_: Any) -> dict[str, list[int]]:
        return {"input_ids": [ord(char) for char in text]}


CHAT = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "q?"},
    {"role": "assistant", "content": "ans"},
]


def test_tokenize_example_puts_the_loss_on_the_answer_and_end_token_only() -> None:
    tokens = tokenize_example(FakeTokenizer(), CHAT, max_length=100)

    assert tokens is not None
    learned = "".join(
        chr(t)
        for t, label in zip(tokens["input_ids"], tokens["labels"], strict=True)
        if label != IGNORED
    )
    assert learned == "ans|"
    assert len(tokens["labels"]) == len(tokens["input_ids"])


def test_tokenize_example_leaves_out_chats_over_max_length() -> None:
    assert tokenize_example(FakeTokenizer(), CHAT, max_length=10) is None


def test_tokenize_example_needs_the_answer_last() -> None:
    with pytest.raises(ValueError, match="assistant"):
        tokenize_example(FakeTokenizer(), CHAT[:2], max_length=100)


def test_tokenize_by_kind_groups_and_counts_too_long() -> None:
    long_chat = [*CHAT[:2], {"role": "assistant", "content": "a" * 200}]
    examples = [
        {"kind": "grounded", "messages": CHAT},
        {"kind": "general", "messages": CHAT},
        {"kind": "general", "messages": long_chat},
    ]

    by_kind, too_long = tokenize_by_kind(FakeTokenizer(), examples, max_length=100)

    assert {kind: len(exs) for kind, exs in by_kind.items()} == {"general": 1, "grounded": 1}
    assert too_long == 1
    assert answer_tokens(by_kind["general"]) == len("ans|")


def test_load_examples_reads_one_example_per_line(tmp_path: Path) -> None:
    path = tmp_path / "train.jsonl"
    path.write_text('{"kind": "general"}\n\n{"kind": "refusal"}\n')

    assert [ex["kind"] for ex in load_examples(path)] == ["general", "refusal"]


def test_logits_from_just_before_the_answer_give_the_same_loss() -> None:
    torch = pytest.importorskip("torch")
    from transformers.loss.loss_utils import ForCausalLMLoss

    torch.set_num_threads(1)  # on macOS, threaded kernels crash after other suites' imports
    torch.manual_seed(0)
    vocab = 11
    labels = torch.tensor(
        [
            [IGNORED, IGNORED, IGNORED, IGNORED, 5, 6, 7, IGNORED],  # padded on the right
            [IGNORED, IGNORED, IGNORED, IGNORED, IGNORED, 3, 4, 9],
        ]
    )
    logits = torch.randn(2, 8, vocab)

    keep = answer_positions(labels)

    assert keep == 5  # from position 3, just before the earliest answer token (4)
    full = ForCausalLMLoss(logits, labels, vocab)
    cut = ForCausalLMLoss(logits[:, -keep:].contiguous(), labels[:, -keep:], vocab)
    assert torch.allclose(full, cut)


def test_a_batch_without_answer_tokens_keeps_every_position() -> None:
    torch = pytest.importorskip("torch")

    assert answer_positions(torch.full((1, 6), IGNORED)) == 6
