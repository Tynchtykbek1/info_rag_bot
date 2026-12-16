import json

from scripts import add_gold_examples as add
from scripts.eval_card_retrieval import Case


def test_only_single_label_answerable_cases_from_chosen_splits_are_planned():
    cases = [Case("tune", "s", "q1", ("a",)), Case("tune", "s", "q2", ("a", "b")),
             Case("tune", "s", "q3", ("none",)), Case("check", "s", "q4", ("a",))]
    assert dict(add.plan_additions(cases, {"tune"})) == {"a": ["q1"]}


def test_apply_skips_duplicates_and_backs_up(tmp_path):
    path = tmp_path / "cat.jsonl"
    path.write_text(json.dumps({"intent_id": "a", "examples": ["Где  Квестура?"]}, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    counts = add.apply_additions(path, {"a": ["где квестура?", "новый вопрос"]}, dry_run=False)
    assert (counts["added"], counts["duplicate"]) == (1, 1)
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["examples"] == ["Где  Квестура?", "новый вопрос"]
    assert len(list(tmp_path.glob("cat.jsonl.bak-*"))) == 1


def test_dry_run_writes_nothing(tmp_path):
    path = tmp_path / "cat.jsonl"
    original = json.dumps({"intent_id": "a", "examples": ["x"]}) + "\n"
    path.write_text(original, encoding="utf-8")
    assert add.apply_additions(path, {"a": ["y"]}, dry_run=True)["added"] == 1
    assert path.read_text(encoding="utf-8") == original
    assert not list(tmp_path.glob("*.bak-*"))
