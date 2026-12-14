# Answer evaluation

How well each model setup answers steel slag questions, how the scores are computed, how to read
them, and what the current results say.

**Where things stand (2026-12-13, judge: Gemini 3.8 Flash):** Gemini + RAG scores 0.87 out of 1.
The best Qwen setup, fine-tuned v2 + RAG, scores 0.78: clearly better than fine-tuned v1 + RAG
(0.67) and plain Qwen + RAG (0.70), but not clearly better than plain Qwen sent v2's prompt
(0.75). RAG is the biggest single gain: about +0.4 for both base and fine-tuned Qwen.

## Setups

All setups answer the same questions. Settings are in the `answer_eval:` section of
[`configs/base.yaml`](../configs/base.yaml).

| Setup | Model | RAG | Prompt |
| --- | --- | --- | --- |
| `raw_qwen` | Qwen3-8B | no | `answer_without_sources` |
| `finetuned_qwen` | Qwen3-8B fine-tuned v1 | no | `answer_without_sources` |
| `qwen_rag` | Qwen3-8B | yes | `answer_question` (the chat's) |
| `finetuned_qwen_rag` | Qwen3-8B fine-tuned v1 | yes | `answer_question` (the chat's) |
| `finetuned_v2_rag` | Qwen3-8B fine-tuned v2 | yes | `answer_question_slm` (the prompt v2 was trained on) |
| `qwen_rag_slm_prompt` | Qwen3-8B | yes | `answer_question_slm`: separates v2's prompt from its fine-tuning |
| `gemini_rag` | Gemini 3.1 Pro | yes | `answer_question` (the chat's) |

## Test set

[`configs/answer_eval.yaml`](../configs/answer_eval.yaml): 100 questions. Paper questions come
from papers held out of fine-tuning, so the fine-tuned models cannot have memorised them. There
are no reference answers; each answerable question lists the key facts a correct answer must
state.

| Type | Questions | What it asks |
| --- | --- | --- |
| `paper_value` | 25 | a number reported by one paper |
| `paper_why` | 20 | a reason or mechanism from one paper |
| `table` | 20 | a value from the extraction tables |
| `general` | 15 | domain knowledge, no single paper |
| `unanswerable` | 20 | no paper answers it, or off-topic; the right answer is to say so |

## Running it

```bash
uv run evaluate-answers                 # each setup answers the questions
uv run judge-answers                    # Gemini grades each answer against the key facts
uv run score-answers --judge-model gemini-3.8-flash               # scores, intervals, gaps
uv run score-answers --judge-model gemini-3.8-flash --no-penalty  # same, without the penalty
```

`score-answers` writes three files per judge to `reports/answer_eval/`:

| File | One row per |
| --- | --- |
| `scores.<judge>.csv` | setup and question: verdict and 0-1 score |
| `intervals.<judge>.csv` | setup: mean score and its 95% interval |
| `gaps.<judge>.csv` | pair of setups: gap, its 95% interval, and whether it is significant |

`--no-penalty` adds `.no_penalty` to each name. Only compare setups graded by the same judge.

## How to read the scores

**Score per question (0 to 1).** An answerable question scores on how many of its needed key
facts the answer gets: all of them 1, none 0, otherwise 0.75, 0.5 or 0.25. A wrong claim takes
0.25 off unless the judge still calls the answer correct. An unanswerable question scores the
judge's overall verdict: 1 correct (it says no paper answers it), 0.5 partial, 0 incorrect. A
setup's score is the mean over all 100 questions.

**With or without the penalty.** The penalty punishes wrong numbers and claims, which matters
most for a tool researchers trust for values. The no-penalty score shows coverage alone. Report
both; a setup that gains a lot without the penalty is getting facts right but adding wrong ones.

**95% interval.** The 100 questions are a sample; a different 100 would give slightly
different means. The interval is the range the mean would likely fall in across such samples.
It is computed by redrawing the 100 questions with replacement 10,000 times (fixed seed, so
reruns give the same numbers) and keeping the middle 95% of the means.

**Gap.** The difference between two setups' means on the same questions. Its interval is
computed the same way, redrawing the same questions for both setups so question difficulty
cancels out. A gap is **significant** when its interval does not include 0; otherwise the two
setups cannot be told apart on this test set.

Rules of thumb:

- With 100 questions, gaps under about 0.07 are rarely significant.
- Per-type means use only 15 to 25 questions; their intervals are about ±0.15, so do not claim
  a difference between types from them.
- Overlapping setup intervals do not mean a gap is insignificant; check the gap itself.
- The intervals cover only the choice of questions. Each answer was judged once, so judge
  variability is not included.

## Results

### Scores (with penalty)

| Setup | Mean | 95% interval | paper_value | paper_why | table | general | unanswerable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemini_rag` | 0.870 | 0.810 to 0.925 | 0.81 | 0.86 | 0.81 | 0.88 | 1.00 |
| `finetuned_v2_rag` | 0.777 | 0.713 to 0.840 | 0.72 | 0.81 | 0.68 | 0.73 | 0.95 |
| `qwen_rag_slm_prompt` | 0.750 | 0.677 to 0.815 | 0.75 | 0.79 | 0.74 | 0.65 | 0.80 |
| `qwen_rag` | 0.700 | 0.620 to 0.775 | 0.61 | 0.71 | 0.66 | 0.62 | 0.90 |
| `finetuned_qwen_rag` | 0.667 | 0.585 to 0.748 | 0.66 | 0.59 | 0.60 | 0.70 | 0.80 |
| `raw_qwen` | 0.292 | 0.217 to 0.372 | 0.09 | 0.26 | 0.12 | 0.48 | 0.60 |
| `finetuned_qwen` | 0.242 | 0.175 to 0.312 | 0.14 | 0.29 | 0.12 | 0.57 | 0.20 |

Without the penalty the order is the same; `finetuned_v2_rag` rises most, to 0.833 (0.773 to
0.890), against 0.873 for `gemini_rag`.

### Key gaps

| Comparison | With penalty | Without penalty |
| --- | --- | --- |
| RAG: `qwen_rag` over `raw_qwen` | +0.41 (+0.30 to +0.51) ✔ | +0.41 (+0.31 to +0.51) ✔ |
| v2 over v1: `finetuned_v2_rag` over `finetuned_qwen_rag` | +0.11 (+0.02 to +0.21) ✔ | +0.16 (+0.07 to +0.25) ✔ |
| v2 over base: `finetuned_v2_rag` over `qwen_rag` | +0.08 (+0.00 to +0.16) ✔ | +0.11 (+0.04 to +0.18) ✔ |
| Fine-tuning alone: `finetuned_v2_rag` over `qwen_rag_slm_prompt` | +0.03 (−0.04 to +0.10) ✘ | +0.04 (−0.02 to +0.09) ✘ |
| Prompt alone: `qwen_rag_slm_prompt` over `qwen_rag` | +0.05 (−0.03 to +0.13) ✘ | +0.07 (−0.01 to +0.14) ✘ |
| v1 vs base: `qwen_rag` over `finetuned_qwen_rag` | +0.03 (−0.03 to +0.10) ✘ | +0.05 (−0.01 to +0.11) ✘ |
| Gemini over v2: `gemini_rag` over `finetuned_v2_rag` | +0.09 (+0.03 to +0.16) ✔ | +0.04 (−0.02 to +0.10) ✘ |

✔ significant, ✘ not significant. All 21 pairs are in `gaps.<judge>.csv`.

### What this says

- **RAG matters most.** Without sources, Qwen gets almost no paper numbers right (0.09 on
  `paper_value`); with them it scores 0.6 to 0.8.
- **v2 is the best Qwen setup and a clear step up from v1,** which was no better than base Qwen.
- **Most of v2's gain over base Qwen may come from its prompt.** Base Qwen with the same prompt
  is not significantly behind v2, and the prompt alone is not significantly ahead of the old
  one. More questions would be needed to split the gain between the two.
- **Gemini is still ahead of v2 with the penalty** (v2 makes more wrong claims). Without the
  penalty the two cannot be told apart.
- **v2 declines unanswerable questions well** (0.95, against 0.80 for base Qwen with the same
  prompt).
