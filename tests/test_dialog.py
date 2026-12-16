from types import SimpleNamespace

import pytest

from messina_info.dialog import is_link_request, looks_like_followup, merge_hits


@pytest.mark.parametrize("text, expected", [
    ("дай ссылку", True), ("а где ссылка?", True), ("мне нужен источник", True),
    ("я перешёл по ссылке от квестуры и там ничего не открывается уже неделю", False), ("где фото", False),
])
def test_link_request(text, expected):
    assert is_link_request(text) is expected


@pytest.mark.parametrize("text, score, expected", [
    ("А копии нужны?", .9, True), ("то есть лучше позже?", .9, True), ("он на аннунциате?", .9, True),
    ("где искать жилье", .9, False), ("когда дедлайн", .3, True), ("Какие документы нужны?", .9, False),
])
def test_followup_markers_and_weak_matches(text, score, expected):
    assert looks_like_followup(text, score, .6) is expected


def test_merge_alternates_without_repeats():
    def hits(*ids):
        return [SimpleNamespace(intent=SimpleNamespace(intent_id=i)) for i in ids]

    merged = merge_hits(hits("a", "b", "c"), hits("d", "a", "e"), 4)
    assert [hit.intent.intent_id for hit in merged] == ["a", "d", "b", "c"]
