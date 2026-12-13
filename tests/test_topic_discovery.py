import builtins
import csv
import json
import math

import numpy as np
import pytest

from scripts import topic_discovery as topic


def export(path, *messages):
    path.write_text(json.dumps({"name": "Synthetic export", "messages": messages}), encoding="utf-8")
    return path


def message(message_id, year, text, **metadata):
    return {"type": "message", "id": message_id, "date": f"{year}-08-15T12:00:00", "text": text, **metadata}


def e5_vector(cosine, *, other_sign=1):
    return [cosine, other_sign * math.sqrt(1 - cosine**2), 0, 0]


def test_topic_discovery_reports_redacted_topics_and_channel_coverage(tmp_path, monkeypatch, capsys):
    q1 = "Where can I submit my housing application?"
    q2 = "How do students apply for university housing?"
    q3 = "What documents are required for student accommodation?"
    q4 = "Where can I apply for the annual bus pass?"
    private = ["Synthetic Person", "person@example.com", "+39 333 123 4567", "@private", "user123456789",
               "https://example.org/status", "RSSMRA85T10A562S"]
    group = export(
        tmp_path / "group.json",
        message(1, 2026, q1 + " " + " ".join(private)),
        message(2, 2026, q2),
        message(3, 2025, q3),
        message(4, 2024, q4),
        message(5, 2023, "   ".join(q1.upper().split())),
        message(6, 2026, "This is a statement.", **{"from": private[0], "from_id": private[4]}),
        message(7, 2026, "Где сегодня работает ближайшая библиотека?"),
        message(8, 2026, "Кто летит из Мессины в Милан на этой неделе?"),
        message(9, 2026, "Where is it?"),
        message(10, 2026, "Where can I find " + "long " * 100 + "lecture notes?"),
    )
    channel_text = ("Housing announcement\n🇷🇺\nДокументы для получения места в общежитии.\n—\n"
                    "🇬🇧\nApply for student housing by submitting your documents.\n"
                    "t.me/MessinaInfo | instagram.com/messinainfo")
    channel = export(
        tmp_path / "channel.json",
        message(21, 2024, channel_text),
        message(22, 2025, "Apply online for your annual public transport pass."),
        message(23, 2026, "The basketball team holds trials at the sports center."),
    )
    calls = []

    class FakeEmbedder:
        model_name = "topic-fake"
        dimension = 4

        def encode(self, texts):
            calls.append(list(texts))
            vectors = {
                q1: [1, 0, 0, 0], q2: e5_vector(.98, other_sign=-1), q3: e5_vector(.84), q4: [0, 0, 1, 0],
                "Housing announcement\n\nДокументы для получения места в общежитии.": e5_vector(.98, other_sign=-1),
                "Housing announcement\n\nApply for student housing by submitting your documents.": [1, 0, 0, 0],
                "Apply online for your annual public transport pass.": [0, 0, .85, math.sqrt(1 - .85**2)],
                "The basketball team holds trials at the sports center.": [0, 0, 0, -1],
            }
            assert all(text.startswith("query: ") for text in texts)
            return np.array([vectors[text.removeprefix("query: ")] for text in texts])

    data = tmp_path / "data"
    monkeypatch.setattr(topic, "DATA_DIR", data)
    monkeypatch.setattr(topic, "SentenceTransformerEmbeddingProvider", FakeEmbedder)
    args = ["--group", str(group), "--channel", str(channel), "--k", "2"]

    assert topic.main(args) == 0
    captured = capsys.readouterr()
    assert not captured.err
    assert "Questions=4 · clusters=2" in captured.out
    assert "top 10=100.00% · top 30=100.00% · top 60=100.00%" in captured.out
    assert "Channel posts with at least one best match=2/3" in captured.out
    assert "| 1 | 3 | 75.00% | 66.67% | 1.000 |" in captured.out
    assert "| 2 | 1 | 25.00% | 100.00% | 0.850 |" in captured.out
    recent_table = captured.out.split("2026-majority clusters", 1)[1]
    assert "showing 1 of 1" in recent_table and "| 2 |" not in recent_table

    report = (data / "topic_report.md").read_text(encoding="utf-8")
    assert "Questions by year · 2025 (1), 2026 (2)" in report
    assert "Best-match publication years · 2024 (3)" in report
    assert "Best-match publication years · 2025 (1)" in report
    assert "TF-IDF keywords ·" in report
    assert q1 in report and all(question not in captured.out for question in (q1, q2, q3, q4))
    with (data / "topic_clusters.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["cluster_id", "year", "redacted_question"]
        rows = [(row["cluster_id"], row["year"], row["redacted_question"]) for row in reader]
    assert rows == [("1", "2026", q1), ("1", "2026", q2), ("1", "2025", q3), ("2", "2024", q4)]
    assert all(value not in report and value not in captured.out for value in private)
    assert [len(texts) for texts in calls] == [4, 4]
    assert len(list((data / "topic_embeddings").glob("*.npy"))) == 2
    assert topic.main(args) == 0
    assert capsys.readouterr().out == captured.out
    assert (data / "topic_report.md").read_text(encoding="utf-8") == report
    assert len(calls) == 2


def test_numpy_fallback_is_deterministic_when_sklearn_is_absent(monkeypatch):
    original_import = builtins.__import__

    def import_without_sklearn(name, *args, **kwargs):
        if name == "sklearn.cluster":
            raise ModuleNotFoundError(name="sklearn")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_sklearn)
    vectors = np.array([[1, 0], [.96, .28], [-1, 0], [-.96, -.28]])
    labels, method = topic.cluster_vectors(vectors, .25, 2)
    assert "NumPy spherical k-means (scikit-learn unavailable, k=2)" == method
    assert len(set(labels)) == 2
    assert labels[0] == labels[1] and labels[2] == labels[3]
    assert np.array_equal(labels, topic.cluster_vectors(vectors, .25, 2)[0])


def test_bad_export_error_does_not_expose_post_metadata(tmp_path, capsys):
    group = export(tmp_path / "group.json")
    channel = export(tmp_path / "channel.json", {"type": "message", "id": 781263, "date": "private input"})
    with pytest.raises(SystemExit) as error:
        topic.main(["--group", str(group), "--channel", str(channel)])
    assert error.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "Topic discovery failed (TelegramExportError).\n"
