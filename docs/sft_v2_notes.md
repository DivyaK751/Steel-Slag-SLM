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

**Second 3-paper run, with the table cap.** The median evidence was 11,524 characters, and
11 records were paper_out. But the key passages were in only 18 of 40 key_in records.

- **Cause 1.** Key passages were looked for among only the 15 best-ranked chunks of the
  question's own paper, out of 50 to 100. The reranker already scores every chunk of the
  paper, so step B now looks at all of them, at no extra cost.
- **Cause 2.** A key passage split across two chunks was never matched, because each chunk
  had to hold half of it alone. Matching now goes by sentence, across chunks.
- Added passages end within the top 5, so adding several can't push them past the length
  cut.
- Records now carry `key_unmatched`: key passages that no chunk of the paper holds,
  because the quote lost symbols or words in parsing. About 12% of step A's quotes were
  like this.
- Search hit rate in this run: 27% of questions had all their key passages found by the
  chat's own search (recall 36%, compare 25%). This is strict, since every key passage
  must be present. It's still a weak spot of the team's retrieval worth reporting.

**Third 3-paper run, with whole-paper matching.** The key passages were in 25 of 40 key_in
records. The 15 failures had three causes:

- **10: one slag filled the evidence.** Paper W1525329850 tested 11 samples in dozens of
  durability experiments, so its one slag had about 11,000 characters of rows. The cap
  always kept at least one whole slag, which left no room for passages.
- **About 3: the search found the key chunk but ranked it low.** The length cut then
  dropped it, and step B treated it as "already there".
- **3: quotes not in the paper's text.** These are paraphrased quotes, or step A's "Table N
  reports: ..." sentences, which turn a table into prose.

**Fix: more room, and relevant rows instead of whole slags.**

- **More room.** The fine-tuned model's evidence goes from 12,000 to 20,000 characters
  (about 5,000 tokens, well inside Qwen3-8B's 32k), of which the table may take 8,000. A
  bigger budget alone would mostly fill up with irrelevant rows, which hurts small models.
- **Rows ranked by relevance** (`agents/table_fit.py`, `rag/row_ranking.py`).
  - Every table row is ranked against the question the same way passages are: BM25 picks
    200 and the reranker orders them. The table keeps the best rows that fit.
  - So a steam-test question gets the steam-test rows, not 30 autoclave rows.
  - It costs only reranker time on the GPU, no Gemini.
  - Summary ranges still cover every matching slag, and a note says how many rows are
    shown.
- **Not done: a more compact table layout** (column names once instead of in every row).
  It would save only about 20% and would change what the model reads. Ranking does most of
  the work.
- **Key chunks the length cut dropped now move up** to the top passages; before, only
  missing chunks were added.
- **"Table N reports:" quotes count as present when all their numbers are in the
  evidence.** No chunk holds them word for word. Verbatim table rows ("| 1 | 33.22 | ...")
  are matched as text, as before.
- **Serving and training** must match:
  - qwen3-8b-slag is served with `evidence_max_chars` 20,000 and the same table ranking.
  - Step E's `max_length` must rise from v1's 2,048 to about 9,000 tokens.

**Fourth 3-paper run, with ranked rows and 20,000 characters.** The run is ready for all
papers.

- **Key passages in the evidence:** 37 of 40 key_in records. Two of the three misses are
  quotes not found in the paper's text.
- **Evidence length:** median 19,448 characters.
- **paper_out:** 11 records, none holding its own paper.
- **Finding for the team:** with the same search, the share of questions whose key
  passages survive into the evidence rose from 29% (12,000 characters) to 45% (20,000).
  Explain went from 27% to 53%, recall from 43% to 64%.
  - So the chat's 12,000-character cut drops relevant passages the search did find.
  - Compare and apply stay at about 25%, because they need several passages, often from
    different sections.
- **Full run:** 1,735 questions left, about $10 of reader cost and about 4 hours on the L4.

**Full run (2026-12-06).** All 1,786 questions, $9.74 of reader cost (cap $11), about 4 hours
on the L4.

- **Evidence:** 1,766 questions have it. 20 were read as needing no search ("reply_only").
- **key_in:** key passages are in the evidence for 1,320 of 1,416 records (93%). 906 needed
  a passage added or moved up. 83 quotes (6%) aren't in the paper's text, which matches
  step A's rate of paraphrased quotes.
- **paper_out:** 350 records. 10 count as holding a key passage although their own paper
  was removed; to check (a duplicate paper in the corpus, or a table quote whose numbers
  happen to appear in other slags' rows).
- **Search alone** found every key passage for 36% of questions (recall 43%, calculate 40%,
  explain 37%, compare 34%, apply 24%).
- **Evidence length:** median 13,984 characters. It's lower than the 3-paper test's 19,448,
  because most papers have smaller tables.

## Step C: answers (2026-12-06)

`build-sft-answers` writes the training answer for each step B record.

- **Writer:** gemini-3.8-flash with high thinking, temperature 0.2. Its system message is
  `answer_question_slm` plus `sft_answer_target`; the training example keeps only
  `answer_question_slm`. Pro would cost about three times as much.
- **Code checks** (`evaluation/slm_answer_checks.py`, reusable on the fine-tuned model's
  own answers in steps D and F):
  - every cited label is in the evidence;
  - the last line is "Confidence: <level> - <reason>";
  - high confidence cites at least two papers;
  - the background paragraph holds no numbers or labels;
  - at least 10 words.
  Label brackets are tidied first ("[S1 EXP-4 / Mix 20%]" becomes "[S1]"), as are dashes
  in the confidence line, so a format slip doesn't cost an answer.
- **Numbers not in the evidence aren't dropped by code.** A calculation or comparison
  rightly makes new ones. They are listed for the judge, which must confirm each is
  correctly computed from cited values.
- **Judge** (`judge_sft_answer`, Flash, medium thinking) reports only real problems:
  unsupported claims, wrong values, skipped parts the evidence covers, gaps not stated,
  background problems, wrong confidence. Flash judging Flash may favour its own wording; it
  is checking facts against the evidence, which limits that, and a Pro judge would double
  step C's cost.
- **One rewrite with the problems listed**, then drop. Dropping at once would lose mostly
  the hard questions (compare, apply, calculate), which are the most valuable to train on.
  Dropped answers are kept in the records with their reasons.
- **reply_only records are skipped.** These are knowledge questions the reader mistook for
  small talk, so a one-line reply would be a wrong target. Small talk gets its own examples.

**Budget (2026-12-06).** Gemini is capped at $50 from here (HPML credits, project
`slag-qa-gen`); the VM runs on the capstone credits ($19).

| Gemini item | Target |
|---|---|
| Step C, 1,766 knowledge answers | about $20 |
| Steps B and C for about 400 table questions and 100 small-talk messages | about $8 |
| Step D judge, step F judging | about $7 |
| Reserve | about $15 |

- The writer moves from high to medium thinking to fit this. The pilot shows the tokens per
  answer; if medium answers fall short, high goes back on and the extra sources shrink.
- v1's ~1,000 questions are left out unless money remains. They overlap the knowledge
  questions, while table questions fill a real gap (`[S#]` rows, author-year citations).

**First step C pilot, 3 papers (2026-12-06).** 43 of 46 answers kept, but 27 of them only
after a rewrite, at $0.049 an answer: about $86 for all 1,766, against a $20 target.

- **Most first answers went beyond the evidence:** 22 had unsupported claims, mostly a
  mechanism or consequence Gemini added to complete an explanation ("no chlorides, so no
  corrosion risk"). The judge was right in almost every case checked. Left in, the model
  would learn to invent the "why".
- **Answers were too long and over-formatted:** median 357 words for recall and 466 for
  compare, with headings, LaTeX and "everything else the evidence says" sections. Cause:
  `sft_answer_target` asked for the evidence's other sources, limits and risks in every
  answer.
- **The judge cost as much as the writer**, about 2,500 thinking tokens a call at medium.
- **A few judge flags were nitpicks:** 0.4 written as 0.40, and 0 as 0.00.
- **Fixes:**
  - `sft_answer_target` v5 puts staying inside the evidence first, answers only the
    question asked, and bans headings and LaTeX;
  - the judge runs at low thinking and accepts equal values written differently, and the
    code checks do the same;
  - cached input (most of a rewrite) is priced at Vertex's cached rate.

**Japanese papers broke the key-passage check.** Quote matching kept only a-z and digits, so
a Japanese quote normalized to almost nothing and matched any evidence.

- 17 papers and 272 records were affected.
- 108 key_in records actually hold no key passage. They are still valid examples of saying
  what the evidence lacks, but they aren't the key_in examples they claim to be.
- The 10 paper_out records that seemed to hold their own paper's passages were all this
  bug, apart from one English case: two versions of the same ultrasound-carbonation study
  (W2525848717 and W2526021709). That's a near-duplicate paper, not a pipeline leak.
- **Fix:** matching keeps CJK characters. The 108 records get rebuilt in the next step B
  run, with the table questions.
- Step B's search hit rate (36%) was inflated by these records; the real rate is slightly
  lower.

**Second step C pilot (2026-12-06).** $0.0315 an answer, but only 32 of 51 kept.

- **The low-thinking judge was unreliable.** It used about 90 tokens a call and dropped
  answers for following the rules:
  - it flagged "(Pontikes et al., 2010)" after an [S#] number, which rule 3 requires; its
    summary of the rules had left that rule out;
  - it still flagged 0.40 for 0.4;
  - it called an answer's high confidence wrong, then the rewrite's medium wrong too.
- **Writer:** answers shortened only a little (recall median 357 to 265 words). Its thinking
  was still most of its cost.
- **Vertex's implicit cache gave almost nothing** (1% of input), so rewrites cost full
  price.
- **Fixes:**
  - The judge goes back to medium thinking, but reads only the evidence the answer cites
    (`cited_evidence`: the question, its notes, the cited slags' lines and the cited
    passages). That's about half the characters.
  - Judge v3 states the author-year rule and accepts the answer's confidence wherever the
    rule leaves room for judgement.
  - It drops `missing_part`, which never fired and needs the full evidence.
  - The writer moves to low thinking, with the judge as the safety net. The third pilot
    checks whether the kept rate holds.

**Third step C pilot (2026-12-06).** 49 of 51 kept (21 after a rewrite), at $0.031 an
answer.

- Writer at low thinking: about 790 output tokens an answer. Quality held, because the
  judge sent the unfaithful first answers back.
- The judge's flags were real in the cases checked: invented mechanisms, units changed from
  the source, high confidence on one paper. It is now two thirds of the cost (about 2,900
  thinking tokens a call), but low thinking was proven unreliable.
- Answers are faithful but still detailed: recall median 245 words, compare 392. Some
  include detail the question doesn't need, such as the full experimental procedure.
  Accepted for now: it is faithful, and shorter targets would need another pilot.
- **Decision: answer 1,000 of the 1,766 questions** (`max_answers`), about $31, leaving
  about $13 for steps D and F and small talk.
  - Selection is a fixed hash order, keeping every calculate question.
  - It covers all 104 papers; 21% of the chosen records are paper_out.
  - key_in records are checked again with the fixed matcher, and 170 that don't hold their
    key passages are left out (the Japanese ones and the unmatched quotes).
- **Table questions are dropped for budget.** The knowledge evidence already holds table
  rows, and the answers cite them with author and year, so the model still sees that
  behaviour, just less of it.
- Pilots so far: $5.44 of Gemini.

**First $5 of the full step C run (2026-12-06).** 232 answers written, across all 104 papers;
218 kept. $0.022 an answer, but 95 of the 232 were calculate questions, which are shorter, so
the rest will cost a little more.

- **Numbers:** each number in a cited sentence was checked against the sources that
  sentence cites. Outside calculations, about 28 of 1,224 sentences were flagged. Almost all
  were checker artifacts: "1 373 K" (a thin space), "eight days", list numbering. Two were
  real slips, a value cited to a neighbouring label. That's under 1%.
- **Calculations** checked by hand were right, e.g. (0.290 - 0.187) / 0.290 = 35.5%. When the
  evidence lacked a question's values, the answer said so first and then computed from the
  values the question gave.
- **Format:** no LaTeX left, headings in 2 of 220 answers. 30 answers have a background
  paragraph.

**Full step C run (2026-12-06).** 1,024 records over all 104 papers: 964 kept (335 after a
rewrite), 60 dropped. This run cost $18.25 ($0.0246 an answer); step C in all, $28.79.

- Kept by angle: apply 192/204, calculate 91/95, compare 168/178, explain 261/277, recall
  252/270. Median length 166 (calculate) to 329 words (apply).
- Confidence: high 302, medium 504, low 158.
- The judge's problems with first answers: unsupported 251, wrong_value 110, confidence 62,
  background 54, gap_not_stated 36, other 7. Dropped answers are mostly unsupported (39).
- **Format:** 7 kept answers use headings and 1 uses LaTeX. Step E leaves these 8 out
  rather than editing Gemini's text, so 956 answers go to training. 139 have a background
  paragraph.
- Caching stayed near 1% for the writer and 0% for the judge, as in the pilots.

## Table questions and small talk (2026-12-06)

About $21 of the $50 was left after step C, so the table questions came back.

- **Table questions** (`build-table-qa`). Gemini (medium thinking) reads one training
  paper's extracted values, rendered exactly as the chat shows them, and writes up to 3
  questions: recall, compare or calculate. A user's wording is required: slag type and
  conditions, never "the paper" or a label.
  - Each question lists the numbers its answer needs. It's kept only if all of them are in
    the paper's rows, and they become its key passage ("Table data reports: ..."), which
    step B's existing check reads as numbers that must be in the evidence.
  - Papers come in a fixed hash order, 85 of them for about 250 questions. Papers with only
    chemistry are skipped. Any training paper with catalogue slags counts, not only the 104
    of the knowledge questions.
  - IDs end in "-t<n>", and step C answers all of them outside the 1,000-answer cap.
- **The Japanese records** are rebuilt with `build-sft-evidence --redo-missing-keys`. It
  removes every key_in record whose evidence lacks its key passages (170) and builds them
  again. The 81 with paraphrased quotes will fail the same way, about $0.50 wasted, but
  the rule stays simple.
- **Small talk** (`build-small-talk`): Gemini writes 60 chat and 40 off-topic messages
  once, then replies to each with `answer_question_slm` and the evidence the chat gives
  such a message (the reply instruction). Replies with a label, a confidence line or over
  60 words are dropped. These need no search, so they skip steps B and C.
- **Expected cost:** table questions about $1.50, small talk about $0.30, step B about
  $2.50, step C about $8. That leaves about $9 for step F.

## Step E: training examples and settings (2026-12-06)

`build-sft-v2-dataset` turns kept answers and small talk into chat examples. Each holds
`answer_question_slm`'s instruction as the system message, the question and evidence as the
user message, and Gemini's checked answer. That's exactly what the served model gets.

- **First build:** 990 train and 67 val examples (key_in 703/45, paper_out 193/16, small
  talk 94/6). Left out: 60 answers dropped by the checks and 7 with headings. Table answers
  join when step C has written them: rerun the command.
- **Val holds out whole papers** (5%, by a salted hash). The first build used the plain
  hash, which `paper_split` already uses, so no training paper fell under 5% and val got
  no knowledge examples.
- **Length:** median 6,000 tokens, p95 9,430, max 12,313. `max_length` is 10,240, so 13
  examples (1.3%) are left out. That's safer than risking memory on the L4.
- **Training** (`train-sft --section sft_training_v2`): it starts from the base Qwen3-8B
  again, with the same QLoRA settings as v1 (rank 16, all projections, lr 1e-4, 2 epochs).
  Batch 1 × 16 accumulation keeps 16 examples per step: examples are 4 to 6 times v1's, and
  the logits over the 152k vocabulary grow with them. That's about 125 steps and about 12M
  tokens, roughly 3 to 4 hours on the L4.
- **No thinking traces (step D skipped for now):** examples use the empty think block, as
  in v1 and as the chat serves the model.

**First training attempt ran out of memory (2026-12-07).** The first step failed in the
loss: Qwen3 computes logits over its 152k-word vocabulary at every position, and for a
9,000-token example that's 5.3 GB in float32, on top of 16 GB already in use on the L4.

- **Fix:** the trainer asks for logits only from just before the earliest answer token to
  the end (`logits_to_keep`), with the labels cut the same way. The loss is unchanged,
  since prompt positions were ignored anyway, and a test checks it equals the full one.
  About 600 positions instead of 9,000, so this tensor shrinks about 15-fold.
- Step C and the dataset build had finished: training planned 150 steps (about 1,200
  train examples with the table answers).
- **Too slow at first:** the L4 trained about 200 tokens a second (8.6 minutes a step of
  16 examples of about 6,000 tokens). Two epochs would have taken 16 to 20 hours, about
  $15 of the $19 of capstone credits. The run was restarted with one epoch at lr 2e-4
  (the usual QLoRA rate, so one pass learns about as much): 75 steps, about 8 hours.
