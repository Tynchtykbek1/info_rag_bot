import csv

import numpy as np
import pytest

from messina_info.cards_demo import CardIndex, load_cards
from scripts.eval_cards_heldout import evaluate, print_summary, write_csv
from tests.test_cards_demo import card_data, write_cards


class FakeEmbedder:
    model_name = "heldout-test"
    dimension = 3

    def encode(self, texts):
        vectors = {"A": [1, 0, 0], "B": [0, 1, 0], "C": [0, 0, 1], "R": [1, 1, 1]}
        return np.array([vectors[text.partition(": ")[2][0]] for text in texts])


def make_index(tmp_path):
    path = write_cards(
        tmp_path / "cards.jsonl",
        card_data(id="a", question="A", supporting_message_ids=["b1", "b1", "b2", "c1", "missing"]),
        card_data(id="b", question="B", supporting_message_ids=["a1", "c2"]),
        card_data(id="c", question="C", supporting_message_ids=["c3"]),
    )
    return CardIndex(load_cards(path), FakeEmbedder(), cache_dir=tmp_path)


def test_fixed_sample_excludes_support_and_short_questions(tmp_path):
    index = make_index(tmp_path)
    candidates = {str(i): f"A Held-out test question number {i}?" for i in range(45)}
    questions = {
        **candidates,
        "b1": "B A long question used to support a card",
        "c3": "C Another question used to support a card",
        "short": "A" * 24 + " ",
    }
    rows, _ = evaluate(index, questions, 0.85)
    reordered, _ = evaluate(index, dict(reversed(list(questions.items()))), 0.85)
    assert rows == reordered
    assert len({row.question for row in rows}) == 40
    assert all(row.question in candidates.values() for row in rows)
    with pytest.raises(ValueError, match="Need 40 eligible held-out questions; found 1"):
        evaluate(index, {"short": "A" * 24, "boundary": "A" * 25}, 0.85)


def test_csv_threshold_and_confusion_pairs(tmp_path, capsys):
    index = make_index(tmp_path)
    answered = "A" * 25
    refused = 'R Вопрос, "кавычки"\nвторая строка?'
    questions = {
        "yes": answered, "no": refused,
        "b1": "B1", "b2": "B2", "c1": "C1", "a1": "A1", "c2": "C2", "c3": "C3",
    }
    rows, confusions = evaluate(index, questions, 1.0, sample_size=2)
    assert confusions == {"a": ("b", 2), "b": ("a", 1), "c": ("", 0)}

    path = tmp_path / "heldout.csv"
    write_csv(path, rows)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["question", "top_1_card_id", "top_1_score", "top_2_card_id", "answered", "my_label"]
        records = {row["question"]: row for row in reader}
    assert records[answered] == {
        "question": answered, "top_1_card_id": "a", "top_1_score": "1.0",
        "top_2_card_id": "b", "answered": "yes", "my_label": "",
    }
    assert records[refused]["answered"] == "no"
    assert records[refused]["my_label"] == ""
    assert float(records[refused]["top_1_score"]) == pytest.approx(1 / np.sqrt(3))

    print_summary(rows, confusions, 1.0)
    output = capsys.readouterr().out
    assert "1/2 (50.0%)" in output and "median=" in output and "'a', 'b', 2" in output
    assert all(question not in output for question in (answered, refused, "B1"))
