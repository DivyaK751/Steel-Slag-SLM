"""Turn chat examples into token ids and labels, with the loss on the answer only."""

import json
from pathlib import Path
from typing import Any, Protocol

# Labels with this value are skipped by the loss (PyTorch's cross-entropy ignore_index)
IGNORED = -100


class ChatTokenizer(Protocol):
    """The two tokenizer methods used here (a Hugging Face tokenizer has both)."""

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any: ...

    def __call__(self, text: str, **kwargs: Any) -> Any: ...


def load_examples(path: Path) -> list[dict[str, Any]]:
    """Read one split written by build-sft-dataset (one example per line)."""
    with path.open() as lines:
        return [json.loads(line) for line in lines if line.strip()]


def tokenize_example(
    tokenizer: ChatTokenizer, messages: list[dict[str, str]], max_length: int
) -> dict[str, list[int]] | None:
    """Return input_ids and labels for one chat, or None if it is longer than max_length.

    The labels copy the ids of the last (assistant) message and its end token; every token
    before it (system message, sources, question, the empty think block) is IGNORED, so the
    model learns to write answers, not to repeat its inputs. The chat is rendered as at
    inference: Qwen3's template with thinking off.

    Raises:
        ValueError: If the last message is not the assistant's, or the template renders
            the prompt differently alone than as the start of the full chat.
    """
    if messages[-1]["role"] != "assistant":
        raise ValueError("The last message must be the assistant's answer")
    full = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if not full.startswith(prompt):
        raise ValueError("The chat template renders the prompt differently in the full chat")
    input_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if input_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("The prompt's tokens change when the answer follows it")
    if len(input_ids) > max_length:
        return None
    labels = [IGNORED] * len(prompt_ids) + input_ids[len(prompt_ids) :]
    return {"input_ids": input_ids, "labels": labels}
