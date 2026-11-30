"""Ask the fine-tuned model questions in the terminal and stream its answers.

Each question is answered on its own, as in training: the system message from
prompts/sft_answer.yaml, then the question, optionally with numbered source passages.
The adapters can be switched off to get the base model's answer to the same question.
"""

from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, TextStreamer

from steel_slag_slm.config import SftComparisonSettings
from steel_slag_slm.llm.prompts import PromptTemplate, load_prompt
from steel_slag_slm.training.qlora_model import load_finetuned_model

EXIT_WORDS = {"exit", "quit", "q"}


def read_passages(path: Path) -> list[str]:
    """Read source passages from a text file, one passage per blank-line-separated block."""
    blocks = path.read_text().split("\n\n")
    return [block.strip() for block in blocks if block.strip()]


def chat_messages(
    prompt: PromptTemplate, question: str, passages: list[str] | None = None
) -> list[dict[str, str]]:
    """Build the chat for one question, laid out like the training examples."""
    user = question.strip()
    if passages:
        sources = "\n\n".join(f"[P{n}] {text}" for n, text in enumerate(passages, start=1))
        user = prompt.render_input(question=user, sources=sources).strip()
    return [
        {"role": "system", "content": prompt.instruction.strip()},
        {"role": "user", "content": user},
    ]


def stream_answer(
    model: Any, tokenizer: Any, messages: list[dict[str, str]], max_new_tokens: int
) -> str:
    """Generate an answer greedily, printing it as it is written, and return it."""
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    with torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, streamer=streamer
        )
    new_tokens = output[0, inputs["input_ids"].shape[1] :]
    return str(tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()


def answer_question(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    models: list[str],
    max_new_tokens: int,
) -> None:
    """Print the answer of each requested model ("finetuned" and/or "base")."""
    for name in models:
        if len(models) > 1:
            print(f"\n--- {name} ---")
        if name == "base":
            with model.disable_adapter():
                stream_answer(model, tokenizer, messages, max_new_tokens)
        else:
            stream_answer(model, tokenizer, messages, max_new_tokens)


def run_chat(
    settings: SftComparisonSettings,
    models: list[str],
    passages: list[str] | None = None,
    question: str | None = None,
) -> None:
    """Load the model once, then answer one question or keep asking until "exit"."""
    print("Loading the model (about a minute)...")
    tokenizer = AutoTokenizer.from_pretrained(settings.base_model)
    model = load_finetuned_model(settings.base_model, settings.adapter_dir)
    prompt = load_prompt("sft_answer")
    if passages:
        print(f"Using {len(passages)} source passages: [P1]-[P{len(passages)}]")

    def ask(text: str) -> None:
        messages = chat_messages(prompt, text, passages)
        answer_question(model, tokenizer, messages, models, settings.max_new_tokens)

    if question:
        ask(question)
        return
    print('Ask a question, or type "exit" to stop.')
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text.lower() in EXIT_WORDS:
            return
        if text:
            ask(text)
