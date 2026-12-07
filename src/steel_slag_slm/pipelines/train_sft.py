"""Fine-tune the base model with QLoRA on build-sft-dataset's chat examples.

Reads <data_dir>/train.jsonl and val.jsonl, trains LoRA adapters with the loss on answer
tokens only, and measures val loss separately for each kind of example (general,
generalized, grounded, refusal), first at step 0, where the model is still the base
model. Writes to <output_dir>: checkpoints/ (one per evaluation), adapter/ (the final
LoRA weights and tokenizer), loss_log.json and loss_curves.png, both rewritten after
every evaluation so a run can be watched while it trains.
"""

import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from steel_slag_slm.config import SftTrainingSettings
from steel_slag_slm.training.chat_tokens import (
    IGNORED,
    ChatTokenizer,
    answer_positions,
    load_examples,
    tokenize_example,
)
from steel_slag_slm.training.loss_plots import loss_curves, plot_loss_curves, weighted_val_curve
from steel_slag_slm.training.qlora_model import load_qlora_model

logger = logging.getLogger(__name__)
TokenizedExample = dict[str, list[int]]


@dataclass
class TrainSftReport:
    """What a run trained on and how val loss moved for each kind of example."""

    train_examples: Counter[str] = field(default_factory=Counter)  # by kind
    val_examples: Counter[str] = field(default_factory=Counter)
    too_long: int = 0  # examples over max_length, left out
    steps: int = 0
    # Val loss at step 0 (base model) and at the end, by kind
    val_loss_start: dict[str, float] = field(default_factory=dict)
    val_loss_end: dict[str, float] = field(default_factory=dict)


def tokenize_by_kind(
    tokenizer: ChatTokenizer, examples: list[dict[str, Any]], max_length: int
) -> tuple[dict[str, list[TokenizedExample]], int]:
    """Tokenize examples grouped by kind; also return how many were too long."""
    by_kind: dict[str, list[TokenizedExample]] = defaultdict(list)
    too_long = 0
    for example in examples:
        tokens = tokenize_example(tokenizer, example["messages"], max_length)
        if tokens is None:
            too_long += 1
        else:
            by_kind[example["kind"]].append(tokens)
    return dict(sorted(by_kind.items())), too_long


def answer_tokens(examples: list[TokenizedExample]) -> int:
    """Count the tokens the loss is computed on."""
    return sum(sum(label != IGNORED for label in ex["labels"]) for ex in examples)


def run_train_sft(
    settings: SftTrainingSettings,
    out_dir: Path,
    figure_path: Path | None = None,
    max_steps: int | None = None,
    resume: bool = False,
) -> TrainSftReport:
    """Train the adapters and save them with the loss log and plot.

    max_steps stops early (a quick check that the run fits in memory); resume continues
    from the last checkpoint in out_dir.
    """
    tokenizer = AutoTokenizer.from_pretrained(settings.base_model)
    train_by_kind, train_too_long = tokenize_by_kind(
        tokenizer, load_examples(settings.data_dir / "train.jsonl"), settings.max_length
    )
    val_by_kind, val_too_long = tokenize_by_kind(
        tokenizer, load_examples(settings.data_dir / "val.jsonl"), settings.max_length
    )
    report = TrainSftReport(
        train_examples=Counter({kind: len(exs) for kind, exs in train_by_kind.items()}),
        val_examples=Counter({kind: len(exs) for kind, exs in val_by_kind.items()}),
        too_long=train_too_long + val_too_long,
    )
    train = [example for examples in train_by_kind.values() for example in examples]
    weights = {kind: answer_tokens(examples) for kind, examples in val_by_kind.items()}
    logger.info("Training on %d examples, %d answer tokens", len(train), answer_tokens(train))

    model = load_qlora_model(settings)
    model.print_trainable_parameters()  # about 44M of 8B weights train
    trainer = _AnswerLossTrainer(
        model=model,
        args=_training_arguments(settings, out_dir, max_steps),
        train_dataset=train,
        eval_dataset=val_by_kind,  # one val loss per kind: eval_<kind>_loss
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, padding=True, pad_to_multiple_of=8, label_pad_token_id=IGNORED
        ),
        processing_class=tokenizer,
        callbacks=[_SaveLossCurves(out_dir, figure_path, list(val_by_kind), weights)],
    )
    trainer.train(resume_from_checkpoint=True if resume else None)
    trainer.save_model(str(out_dir / "adapter"))

    curves = loss_curves(trainer.state.log_history, list(val_by_kind))
    report.steps = trainer.state.global_step
    for kind in val_by_kind:
        if curves[kind]:
            report.val_loss_start[kind] = curves[kind][0][1]
            report.val_loss_end[kind] = curves[kind][-1][1]
    return report


def _training_arguments(
    settings: SftTrainingSettings, out_dir: Path, max_steps: int | None
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=settings.epochs,
        max_steps=max_steps or -1,
        per_device_train_batch_size=settings.batch_size,
        per_device_eval_batch_size=settings.batch_size,
        gradient_accumulation_steps=settings.gradient_accumulation,
        learning_rate=settings.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=settings.warmup_fraction,  # a float below 1 is a fraction of all steps
        # 8-bit Adam states, paged to CPU memory if the GPU runs short
        optim="paged_adamw_8bit",
        bf16=True,
        # Examples of similar length share a batch, so little compute goes to padding
        train_sampling_strategy="group_by_length",
        eval_strategy="steps",
        eval_steps=settings.eval_steps,
        eval_on_start=True,  # step 0: the base model's loss, the baseline to beat
        save_strategy="steps",
        save_steps=settings.eval_steps,  # a checkpoint per evaluation, so any can be picked
        logging_steps=settings.logging_steps,
        logging_first_step=True,
        report_to="none",
        seed=settings.seed,
        remove_unused_columns=False,
    )


class _AnswerLossTrainer(Trainer):
    """A Trainer that computes logits only where the loss needs them: from just before the
    answer to the end. The loss is unchanged; the prompt's logits are never built."""

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        keep = answer_positions(inputs["labels"])
        # The labels are cut the same way: the loss pairs each kept logit with the next label
        inputs = {**inputs, "labels": inputs["labels"][:, -keep:], "logits_to_keep": keep}
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)


class _SaveLossCurves(TrainerCallback):
    """After every evaluation, rewrite loss_log.json and the loss plot."""

    def __init__(
        self, out_dir: Path, figure_path: Path | None, kinds: list[str], weights: dict[str, int]
    ) -> None:
        self._out_dir = out_dir
        self._figure_path = figure_path
        self._kinds = kinds
        self._weights = weights

    def on_evaluate(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._out_dir.mkdir(parents=True, exist_ok=True)
        (self._out_dir / "loss_log.json").write_text(json.dumps(state.log_history, indent=1))
        curves = loss_curves(state.log_history, self._kinds)
        val = weighted_val_curve(curves, self._weights)
        for path in filter(None, [self._out_dir / "loss_curves.png", self._figure_path]):
            plot_loss_curves(curves, val, path)


def format_train_sft_summary(report: TrainSftReport, out_dir: Path) -> str:
    """Summarize a run for the terminal: data per kind and val loss from base to end."""
    lines = [f"QLoRA fine-tuning ({out_dir})", f"Steps: {report.steps}"]
    lines.append("            train    val   val loss: base -> end")
    for kind in sorted(report.train_examples | report.val_examples):
        start, end = report.val_loss_start.get(kind), report.val_loss_end.get(kind)
        losses = f"{start:.3f} -> {end:.3f}" if start is not None and end is not None else "-"
        lines.append(
            f"  {kind:<11}{report.train_examples[kind]:>6} {report.val_examples[kind]:>6}"
            f"   {losses}"
        )
    if report.too_long:
        lines.append(f"Left out {report.too_long} examples longer than max_length")
    lines.append(f"Adapter: {out_dir / 'adapter'}")
    return "\n".join(lines)
