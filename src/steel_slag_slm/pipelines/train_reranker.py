"""Fine-tune the reranker on mined examples with sentence-transformers' cross-encoder trainer.

Each step shows the model a batch of questions, each with its answering passage, its mined
hard negatives and a few other questions' passages; the loss rewards scoring the answering
passage highest. Dev questions (other papers) are scored before training and every few steps,
and the checkpoint with the best dev nDCG@10 is kept. Needs a GPU and the "train" group.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from steel_slag_slm.config import RerankerFinetuneSettings
from steel_slag_slm.data.reranker_examples import TrainingExample

logger = logging.getLogger(__name__)
MAX_LENGTH = 512  # tokens the reranker reads, as in CrossEncoderScorer
DEV_METRIC = "eval_dev_ndcg@10"  # the evaluator named "dev", as the trainer reports it


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Where the fine-tuned model is saved and its dev score before and after training."""

    model_dir: Path
    dev_ndcg_before: float
    dev_ndcg_after: float


def training_columns(examples: Sequence[TrainingExample]) -> dict[str, list[str]]:
    """Columns query, positive, negative_1..n, the loss's (anchor, positive, negatives) form.

    Raises:
        ValueError: If there are no examples or they hold different numbers of negatives.
    """
    counts = {len(example.negatives) for example in examples}
    if len(counts) != 1:
        raise ValueError(f"every example needs the same number of negatives, got {counts}")
    columns = {
        "query": [example.query for example in examples],
        "positive": [example.positive for example in examples],
    }
    for i in range(counts.pop()):
        columns[f"negative_{i + 1}"] = [example.negatives[i] for example in examples]
    return columns


def dev_samples(examples: Sequence[TrainingExample]) -> list[dict[str, str | list[str]]]:
    """Dev questions in the reranking evaluator's form: one positive, the mined negatives."""
    return [
        {
            "query": example.query,
            "positive": [example.positive],
            "negative": list(example.negatives),
        }
        for example in examples
    ]


def mixed_precision() -> tuple[bool, bool]:
    """Whether to train in (bf16, fp16): bf16 on GPUs built for it (A100, L4), fp16 on older
    ones (T4), neither on a CPU.

    torch.cuda.is_bf16_supported() also says yes on a T4, which only emulates bf16: training
    there ran several times slower than in fp16.
    """
    import torch  # imported here: heavy, and only needed on a GPU machine

    if not torch.cuda.is_available():
        return False, False
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    return native_bf16, not native_bf16


def train_reranker(
    train: Sequence[TrainingExample],
    dev: Sequence[TrainingExample],
    base_model: str,
    output_dir: Path,
    settings: RerankerFinetuneSettings,
) -> TrainingResult:
    """Fine-tune base_model and save the best checkpoint to output_dir / "final"."""
    # Imported here: the training libraries are heavy and only needed on a GPU machine
    from datasets import Dataset
    from sentence_transformers.base.sampler import BatchSamplers
    from sentence_transformers.cross_encoder import (
        CrossEncoder,
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
    )
    from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
    from sentence_transformers.cross_encoder.losses import CachedMultipleNegativesRankingLoss

    model = CrossEncoder(base_model, max_length=MAX_LENGTH)
    loss = CachedMultipleNegativesRankingLoss(
        model, num_negatives=settings.in_batch_negatives, mini_batch_size=settings.mini_batch_size
    )
    evaluator = CrossEncoderRerankingEvaluator(dev_samples(dev), at_k=10, name="dev")
    bf16, fp16 = mixed_precision()
    args = CrossEncoderTrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=settings.epochs,
        per_device_train_batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        warmup_ratio=settings.warmup_ratio,
        bf16=bf16,
        fp16=fp16,
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # no question sees its own text as negative
        eval_strategy="steps",
        eval_steps=settings.eval_steps,
        save_strategy="steps",
        save_steps=settings.eval_steps,
        save_total_limit=2,
        save_only_model=True,  # no optimizer state: checkpoints are never resumed, only compared
        # Recompute activations in the backward pass: without it the large reranker ran a
        # 15 GB T4 out of memory on the first step
        gradient_checkpointing=True,
        load_best_model_at_end=True,
        metric_for_best_model=DEV_METRIC,
        logging_steps=10,
        seed=settings.seed,
        report_to="none",
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict(training_columns(train)),
        loss=loss,
        evaluator=evaluator,
    )
    before = trainer.evaluate()[DEV_METRIC]
    logger.info("dev nDCG@10 before training: %.4f", before)
    trainer.train()
    after = trainer.evaluate()[DEV_METRIC]
    logger.info("dev nDCG@10 of the best checkpoint: %.4f", after)
    model_dir = output_dir / "final"
    model.save_pretrained(str(model_dir))
    return TrainingResult(model_dir, before, after)
