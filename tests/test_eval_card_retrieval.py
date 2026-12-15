import json

import pytest

from scripts import eval_card_retrieval as ecr


def test_ranking_metrics_count_only_answerable():
    rows = [
        ecr.Row(("a",), ["a", "b"], .9),
        ecr.Row(("b", "c"), ["a", "c"], .5),
        ecr.Row(("a",), ["b", "c"], .4),
        ecr.Row(("none",), ["a"], .8),
    ]
    m = ecr.ranking_metrics(rows, ks=(1, 2))
    assert m["cases"] == 4 and m["answerable"] == 3
    assert m["recall@1"] == round(1 / 3, 3)
    assert m["recall@2"] == round(2 / 3, 3)
    assert m["mrr"] == round((1 + .5) / 3, 3)


def test_operating_point_counts_none_answers_as_wrong():
    rows = [ecr.Row(("a",), ["a"], .9), ecr.Row(("none",), ["a"], .8), ecr.Row(("b",), ["a"], .3)]
    point = ecr.operating_point(rows, .5)
    assert (point["answered"], point["correct"], point["wrong"]) == (2, 1, 1)
    assert point["coverage_of_answerable"] == .5


def test_best_threshold_respects_wrong_limit():
    rows = [ecr.Row(("a",), ["a"], .9), ecr.Row(("none",), ["a"], .8), ecr.Row(("b",), ["b"], .7)]
    assert ecr.best_threshold(rows, 0.0)["threshold"] == .9
    assert ecr.best_threshold(rows, .4)["correct"] == 2


def test_load_cases_checks_gold_alignment(tmp_path):
    questions = tmp_path / "q.jsonl"
    questions.write_text("\n".join(json.dumps({"question": q}) for q in ("x", "y")), encoding="utf-8")
    gold = tmp_path / "g.txt"
    gold.write_text("0 a\n1 none\n", encoding="utf-8")
    cases = ecr.load_cases([("tune", "t", questions, gold)])
    assert [c.gold for c in cases] == [("a",), ("none",)]
    gold.write_text("0 a\n", encoding="utf-8")
    with pytest.raises(ValueError):
        ecr.load_cases([("tune", "t", questions, gold)])
