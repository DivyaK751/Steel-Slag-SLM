# Fine-tuning v2: decisions and remarks

A running log of why the v2 training data is built the way it is. Newest entries last.

## Goal and principles

- The fine-tuned Qwen3-8B learns **behaviour, not facts**: read the chat's evidence, use
  the relevant parts, cite every fact with its label, explain the reasoning, and say what
  the evidence doesn't cover. Facts always come from retrieval at answer time.
- Accuracy first, within a hard Gemini spend cap on every run. Budget: about $89 (capstone
  plus HPML credits); the whole plan is about $57.
- The team's RAG and prompts are not changed. v2 changes go into copies
  (`answer_question_slm`) or into opt-in parameters whose defaults keep the chat's behaviour.

## Leakage

- Training questions come from **train papers only**, and their retrieval searches only
  train papers: the index and the catalogue are filtered with `keep_paper`.
- Evaluation runs on test papers through the full pipeline, with the full index.
- Training on the chat's own retrieval output is not cheating. The model is meant to learn
  how to read that kind of evidence. The answers it sees are about different papers from
  the ones it is tested on.

## When the evidence doesn't cover the question

- The answer says what is missing, gives what is covered with labels, and may add one
  paragraph that starts "General background (not from the sources):". That paragraph has
  no numbers, labels, named studies, standards or methods. Confidence is then low.
- About 20% of questions are "paper_out": their own paper is removed from the evidence,
  both passages and table slags, so the model sees cases like this.

## Answer length

- No word ranges. The length follows from what the question needs and what the evidence
  holds. STYLE lists the parts each kind of question needs, so answers neither pad nor
  skip parts.

## Step B: evidence (2026-12-06)

**Problem found in the first 3-paper run.** The median evidence was 180,000 characters
against a 12,000 limit, and the key passages were in only 8 of 47 key_in records.

- **Cause.** A broad question such as "EAF slag expansion" matches every catalogue slag of
  that type, a few hundred. `build_evidence` never cuts table values; it only drops
  passages. So the table filled the evidence and every passage was dropped, including the
  key passages inserted for training.
- **The team's chat has the same behaviour**, with Gemini as the answer model. Worth
  raising with the team.
- **Fix.** `build_evidence(..., max_table_chars=None)`. The chat passes nothing and is
  unchanged. Step B uses `sft_evidence.max_table_chars` (5,000):
  - Summary ranges (low to high, number of values, number of studies) are computed over
    **all** matching slags. They take at most half the table budget, and they cite only
    the slags whose rows are shown, so there are no labels without rows behind them.
  - Rows go first to slags from the papers the passages come from, then to the others,
    until the budget is used up.
  - A note tells the model the table is partial: "Table rows are shown for N of the M
    slags…".
- **Is the cap less accurate?** No, not for these questions.
  - Without it there were no passages, and the explanation lives in the passages.
  - 180k characters (about 45k tokens) doesn't fit Qwen3-8B's 32k context.
  - The remaining loss is per-slag detail for slags beyond the budget. Their values still
    count in the summary ranges.
- **Serving.** The fine-tuned model must be served with the same `max_table_chars`. This
  goes into the per-model hook for qwen3-8b-slag.
- The 12% "search found the key passages" figure from that run was meaningless, because
  no passages survived. Rerun step B before judging search quality.
