import pytest

from steel_slag_slm.data.reranker_examples import TrainingExample
from steel_slag_slm.pipelines.train_reranker import dev_samples, training_columns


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
