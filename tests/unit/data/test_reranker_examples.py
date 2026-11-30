from steel_slag_slm.data.reranker_examples import (
    TrainingExample,
    TrainingQuestion,
    examples_from_jsonl,
    questions_from_jsonl,
    records_to_jsonl,
)


def test_questions_and_examples_survive_a_round_trip():
    question = TrainingQuestion("W1", 3, "table", "dev", "What CaO?", "45.2", "Títle\n| CaO |", 1)
    example = TrainingExample("What CaO?", "pos", ("n1", "n2"), "train", "W1", "text", 4)

    assert questions_from_jsonl(records_to_jsonl([question])) == [question]
    assert examples_from_jsonl(records_to_jsonl([example])) == [example]
    assert questions_from_jsonl("\n") == []


def test_text_with_unicode_line_separators_stays_one_record():
    # PDFs carry U+2028 and U+0085; JSON keeps them raw, and str.splitlines splits at them
    question = TrainingQuestion("W1", 0, "text", "train", "Fe\u2028O?", "1", "a\x85b\u2029c", 1)
    example = TrainingExample("Fe\u2028O?", "a\x85b", ("c\u2029d",), "dev", "W1", "text", 1)

    assert questions_from_jsonl(records_to_jsonl([question, question])) == [question, question]
    assert examples_from_jsonl(records_to_jsonl([example])) == [example]
