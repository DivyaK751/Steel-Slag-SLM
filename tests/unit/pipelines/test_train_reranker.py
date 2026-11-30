import pytest

from steel_slag_slm.data.reranker_examples import TrainingExample
from steel_slag_slm.pipelines.train_reranker import (
    dev_samples,
    mixed_precision,
    training_columns,
)


def _example(negatives: tuple[str, ...] = ("n1", "n2")) -> TrainingExample:
    return TrainingExample("What CaO?", "pos", negatives, "train", "W1", "table", 2)


def test_training_columns_put_each_negative_in_its_own_column():
    columns = training_columns([_example(), _example(("m1", "m2"))])

    assert list(columns) == ["query", "positive", "negative_1", "negative_2"]
    assert columns["negative_1"] == ["n1", "m1"]
    assert columns["positive"] == ["pos", "pos"]


def test_training_columns_reject_uneven_negatives():
    with pytest.raises(ValueError, match="same number of negatives"):
        training_columns([_example(), _example(("only one",))])


def test_dev_samples_hold_one_positive_and_the_negatives():
    assert dev_samples([_example()]) == [
        {"query": "What CaO?", "positive": ["pos"], "negative": ["n1", "n2"]}
    ]


@pytest.mark.parametrize(
    ("cuda", "major", "expected"),
    [(False, 0, (False, False)), (True, 7, (False, True)), (True, 8, (True, False))],
)
def test_mixed_precision_uses_bf16_only_on_gpus_built_for_it(monkeypatch, cuda, major, expected):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _d: type("P", (), {"major": major})()
    )
    # A T4 (major 7) can still create bf16 tensors by emulation; that must not count
    monkeypatch.setattr(torch.cuda, "_check_bf16_tensor_supported", lambda _d: True, raising=False)

    assert mixed_precision() == expected


def test_lora_config_trains_the_scoring_head_in_full():
    pytest.importorskip("peft")
    from steel_slag_slm.config import load_reranker_finetune_settings
    from steel_slag_slm.pipelines.train_reranker import lora_config

    lora = load_reranker_finetune_settings().lora
    config = lora_config(lora)

    assert (config.r, config.lora_alpha, config.lora_dropout) == (
        lora.rank,
        lora.alpha,
        lora.dropout,
    )
    assert set(config.target_modules) == set(lora.target_modules)
    assert config.modules_to_save == ["classifier"]
