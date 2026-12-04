# Using the fine-tuned Qwen3-8B

The fine-tuned model is a small LoRA adapter (rank 16) on top of `Qwen/Qwen3-8B`. vLLM serves
it next to the base model on the same GPU, so the chat picks one or the other by model name.

- **File:** `qwen3_8b_slag_adapter.tar.gz` in the team Drive
- **Base model:** `Qwen/Qwen3-8B`
- **Name to call it by:** `qwen3-8b-slag`

## 1. Serve it with vLLM (whoever runs the Qwen server)

```bash
tar -xzf qwen3_8b_slag_adapter.tar.gz          # creates ./adapter
vllm serve Qwen/Qwen3-8B --enable-lora --max-lora-rank 16 \
  --lora-modules qwen3-8b-slag=$PWD/adapter
```

Keep any options you already pass (port, GPU memory). The same server now answers both
`Qwen/Qwen3-8B` (base) and `qwen3-8b-slag` (fine-tuned).

Check it works:

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen3-8b-slag",
  "messages": [{"role": "user", "content": "Why does free MgO cause expansion in steel slag?"}],
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

## 2. Add it to LiteLLM (whoever runs the gateway)

Add one entry to the gateway's `model_list`, next to `qwen3-8b`:

```yaml
- model_name: qwen3-8b-slag
  litellm_params:
    model: openai/qwen3-8b-slag
    api_base: <same vLLM URL as qwen3-8b>/v1
```

## 3. Use it from the repo

Register it in `configs/base.yaml` under `llm_gateway.models`:

```yaml
qwen3-8b-slag:
  label: Qwen3 8B (fine-tuned)
  request: {chat_template_kwargs: {enable_thinking: false}}
```

There is no `thinking_request` line on purpose: the adapter was trained with thinking off.

Try it on saved evidence:

```bash
uv run answer "What strength does 20% BOF slag concrete reach?" --evidence evidence.txt --model qwen3-8b-slag
```

Make the chat use it: set `answer_model: qwen3-8b-slag` in `llm_gateway`.

## What to expect

| | Base Qwen3-8B | Fine-tuned |
|---|---|---|
| Cites its sources | usually | always |
| Numbers not in the sources | sometimes | not seen |
| Refuses when the evidence doesn't answer | 5 of 8 | 8 of 8 |
| Answer length | 45-150 words | 15-35 words |

(50 questions from test papers the model never saw in training.)

Known limits, fixed in the next training round:

- **Short answers:** 1-3 sentences, even when asked to explain in detail.
- **Different prompt:** it was trained with its own short prompt, not
  `prompts/answer_question.yaml`, so it may skip the author-year names and the confidence line.
- **Can refuse vague questions** asked without evidence.
- **Thinking off only:** keep `enable_thinking: false`.

## Without the gateway (one GPU, for a quick try)

On a machine with an NVIDIA GPU and the repo installed with `uv sync --group train`, put the
unpacked `adapter/` folder at `models/qwen3_8b_slag_lora/adapter`, then:

```bash
uv run chat-sft            # ask questions in the terminal
uv run chat-sft --both     # fine-tuned answer, then the base model's
```
