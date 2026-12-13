import csv
import json
from types import SimpleNamespace

from messina_info.intent_demo import Decision, LLMSelector, TopOneSelector
from messina_info.intent_retrieval import IntentHit, IntentRankings
from scripts.eval_intents import IntentEvaluation


def test_gold_heldout_joins_by_id_and_scores_cached_decisions(tmp_path, capsys):
    intents = [SimpleNamespace(intent_id=intent_id, title=intent_id, examples=("synthetic",), not_confused_with=())
               for intent_id in ("docs", "timing")]
    hits = (IntentHit(intents[0], .95), IntentHit(intents[1], .60))
    answers = {
        1: ("none", []), 2: ("answer", ["docs"]), 3: ("answer", ["timing"]), 4: ("none", []),
        7: ("multi", ["docs", "timing"]), 8: ("answer", ["timing"]), 9: ("clarify", ["docs"]),
    }

    class Provider:
        model = "fake"

        def generate_json(self, system, prompt, **kwargs):
            row = int(json.loads(prompt)["question"].split()[-1])
            decision, ids = answers[row]
            return json.dumps({"decision": decision, "intent_ids": ids})

    selector = LLMSelector(Provider(), cache_dir=tmp_path / "cache")
    for row in answers:
        selector.select_strict(f"private question {row}", hits)
    index = SimpleNamespace(intents=intents, rank=lambda *args, **kwargs: IntentRankings({"hybrid": hits}, {}))
    source = tmp_path / "labeled.csv"
    source.write_text("n,question\n" + "".join(f"{n},private question {n}\n" for n in range(9, 0, -1)), encoding="utf-8")
    labels = tmp_path / "gold.csv"
    labels.write_text("n,gold_intent,alt_ok\n1,none,\n2,clarify,docs\n3,docs,\n4,docs,\n5,docs,\n"
                      "6,unsure,\n7,clarify,\n8,docs,timing\n9,clarify,\n", encoding="utf-8")
    output = tmp_path / "predictions.csv"
    evaluation = IntentEvaluation(index, {"top1": TopOneSelector(), "llm": selector})
    evaluation.gold_heldout(source, labels, output)

    summary = capsys.readouterr().out
    assert "rows=8 unsure_excluded=1" in summary
    assert "top1 correct=5 wrongly_answered=3 wrong_intent=0 wrongly_refused=0 cache_miss=0" in summary
    assert "llm correct=4 wrongly_answered=1 wrong_intent=1 wrongly_refused=1 cache_miss=1" in summary
    assert "private" not in summary and "private" not in output.read_text(encoding="utf-8-sig")
    assert selector.provider_calls == len(answers)
    with output.open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["n"]: row for row in csv.DictReader(stream)}
    assert "6" not in rows
    assert rows["2"]["llm_outcome"] == "correct"
    assert rows["5"]["llm_outcome"] == "cache_miss" and rows["5"]["llm_decision"] == ""
    assert rows["7"]["llm_outcome"] == "wrongly_answered"


def test_llm_latency_separates_wait_and_excludes_cache_failures_and_retries(tmp_path, capsys):
    now = 0.0
    calls = iter((.25, TimeoutError(), .75, .5, "bad JSON"))
    intent = SimpleNamespace(intent_id="docs", title="Docs", examples=("synthetic",), not_confused_with=())
    hits = (IntentHit(intent, .95),)

    def advance(seconds):
        nonlocal now
        now += seconds

    class Provider:
        model = "fake"

        def generate_json(self, *args, **kwargs):
            result = next(calls)
            if isinstance(result, TimeoutError):
                advance(.125)
                raise result
            if isinstance(result, str):
                advance(1)
                return result
            advance(result)
            return '{"decision":"none","intent_ids":[]}'

    index = SimpleNamespace(rank=lambda question, **kwargs: IntentRankings({"hybrid": hits}, {
        "dense_rank": .125, "bm25_rank": .0625, "hybrid_fusion": .0625, "dense_aggregation": 9,
    }))
    selector = LLMSelector(Provider(), cache_dir=tmp_path, max_rps=.5, max_retries=1,
                           clock=lambda: now, sleep=advance, jitter=lambda *_: 0)
    evaluation = IntentEvaluation(index, {"llm": selector})
    for question in ("first", "first", "retried", "second", "invalid"):
        evaluation.classify(question, baselines=True)
    evaluation.print_latency()

    lines = capsys.readouterr().out.splitlines()
    assert lines[-3:] == [
        "llm_rate_limit_wait total=4500.00 ms n=5 attempts",
        "llm_provider_call latency median=375.00 ms p95=487.50 ms n=2",
        "llm_end_to_end (hybrid retrieval + provider call) latency median=625.00 ms p95=737.50 ms n=2",
    ]


def test_failed_llm_calls_are_excluded_from_every_group(tmp_path, capsys):
    intent = SimpleNamespace(intent_id="docs", title="title", examples=("synthetic",), not_confused_with=(),
                             existing_card_id="card", answer="stored answer")
    hits = (IntentHit(intent, .95),)

    class Provider:
        model = "fake"

        def generate_json(self, system, prompt, **kwargs):
            question = json.loads(prompt)["question"]
            if question == "private failure":
                raise TimeoutError("private key")
            if question == "private answer":
                return '{"decision":"answer","intent_ids":["docs"]}'
            return '{"decision":"none","intent_ids":[]}'

    def rank(question, *, include_baselines, k):
        modes = ("dense", "bm25", "hybrid") if include_baselines else ("hybrid",)
        return IntentRankings({mode: hits for mode in modes}, {})

    index = SimpleNamespace(intents=(intent,), rank=rank)
    selector = LLMSelector(Provider(), cache_dir=tmp_path / "cache", max_retries=0)
    evaluation = IntentEvaluation(index, {"llm": selector})
    evaluation.dev([{"intent_id": "docs", "question": question} for question in ("private answer", "private failure")])
    evaluation.out_of_scope([
        {"group": group, "question": question}
        for group in ("permesso", "off_topic")
        for question in ("private none", "private failure", "private answer")
    ], limit=2)
    source = tmp_path / "labeled.csv"
    source.write_text("n,question,effective_label,top_1_card_id\n1,private failure,should_refuse,card\n"
                      "2,private answer,correct,card\n3,private none,correct_refusal,card\n", encoding="utf-8")
    output = tmp_path / "decisions.csv"
    evaluation.heldout(source, output, limit=2)
    summary = capsys.readouterr().out
    assert "dev llm final decision accuracy 1/1 (100.0%)" in summary
    for group in ("permesso", "off_topic"):
        assert f"out-of-scope {group} llm refusal rate 1/1 (100.0%)" in summary
    assert "held-out llm expected refusals 0/0 (n/a)" in summary
    assert summary.count("valid=1 failed=1 (1/2 (50.0%) failed) INVALID RUN") == 4
    assert "private" not in summary
    assert output.read_text(encoding="utf-8-sig").splitlines() == [
        "n,llm_decision,llm_intent_ids", "1,error,", "2,answer,docs",
    ]


def test_dev_reports_hybrid_recall_confusions_and_top_two_policy(capsys):
    intents = {
        intent_id: SimpleNamespace(intent_id=intent_id, examples=["synthetic"] * count)
        for count, intent_id in enumerate("abcdefgh", 4)
    }
    rows = [
        ("a", "ab", .85), ("a", "ba", .92), ("a", "bcdea", .93),
        ("b", "ba", .91), ("b", "ba", .83), ("b", "acb", .93),
        ("h", "abcdefgh", .92),
    ]
    questions = {f"private question {i}": row for i, row in enumerate(rows)}
    cases = [{"question": question, "intent_id": row[0]} for question, row in questions.items()]

    def rank(question, *, include_baselines, k):
        assert include_baselines and k == 8
        _, prefix, second = questions[question]
        order = list(dict.fromkeys([*prefix, *intents]))
        scores = [.95, second, .75, .74, .73, .72, .71, .70]
        hits = tuple(IntentHit(intents[intent_id], score) for intent_id, score in zip(order, scores, strict=True))
        return IntentRankings({mode: hits for mode in ("dense", "bm25", "hybrid")}, {})

    def select(question, candidates):
        assert len(candidates) == 5
        return Decision("answer", (candidates[0].intent.intent_id,))

    index = SimpleNamespace(intents=tuple(intents.values()), rank=rank)
    IntentEvaluation(index, {"top1": SimpleNamespace(select=select)}).dev(cases)

    summary = capsys.readouterr().out
    assert "dev hybrid recall@1 3/7 (42.9%), recall@3 5/7 (71.4%), recall@5 6/7 (85.7%), recall@8 7/7 (100.0%)" in summary
    assert "dev hybrid confusions: a -> b (2), b -> a (1), h -> a (1)" in summary
    assert "top-2 policy acceptable 4/7 (57.1%)" in summary
    assert "margin < 0.06 among acceptable pairs 2/4 (50.0%)" in summary
    assert "  a 1/3 (33.3%), training examples=4\n  b 2/3 (66.7%), training examples=5\n" in summary
    assert "  h " not in summary
    assert "private question" not in summary


def test_heldout_report_uses_effective_labels_without_exposing_questions(tmp_path, capsys):
    intent = SimpleNamespace(intent_id="docs", existing_card_id="card", answer="private answer")
    hits = (IntentHit(intent, .95),)
    index = SimpleNamespace(
        intents=(intent,),
        rank=lambda question, **kwargs: IntentRankings({"hybrid": hits}, {"hybrid_fusion": .01}),
    )
    selectors = {
        "top1": SimpleNamespace(select=lambda question, candidates: (
            Decision("answer", ("docs",)) if question == "private question A" else Decision("none")
        )),
        "llm": SimpleNamespace(select=lambda question, candidates: Decision("clarify", ("docs",))),
    }
    source = tmp_path / "labeled.csv"
    source.write_text(
        "n,question,top_1_card_id,my_code,effective_label\n"
        "1,private question A,card,c,correct\n"
        "2,private question B,card,o,should_refuse\n"
        "3,private question C,card,o,correct_refusal\n",
        encoding="utf-8",
    )
    output = tmp_path / "decisions.csv"
    IntentEvaluation(index, selectors).heldout(source, output)
    summary = capsys.readouterr().out
    assert "top1 correct card retained 1/1" in summary
    assert "top1 expected refusals 2/2" in summary
    assert "llm expected refusals 0/2" in summary
    assert "private" not in summary
    with output.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [
            ["n", "top1_decision", "top1_intent_ids", "llm_decision", "llm_intent_ids"],
            ["1", "answer", "docs", "clarify", "docs"],
            ["2", "none", "", "clarify", "docs"],
            ["3", "none", "", "clarify", "docs"],
        ]
