"""Unit tests for evaluate.py — the StayLocal scorer.

The scorer is small and pure, so every branch is exercised directly:
normalisation, per-field comparison, per-instance scoring (fields, evidence,
abstention), aggregation, and the two `main()` modes (ceiling replay and a
prediction file).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # evaluate.py lives at the repo root
    sys.path.insert(0, str(ROOT))

import evaluate  # noqa: E402


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def make_instance(**overrides):
    """A minimal instance shaped like one row of data/test.jsonl."""

    inst = {
        "instance_id": "t-1",
        "subset": "meetings",
        "level": "L1",
        "document": "Priya: decision, ship the offsite note 1. Owner Priya.",
        "gold": {"decision": "ship the offsite note 1", "owner": "Priya"},
        "evidence": {"decision": "ship the offsite note 1", "owner": "Priya"},
        "abstain": [],
    }
    inst.update(overrides)
    return inst


def perfect_pred(inst):
    """The prediction a perfect system would emit for `inst`."""

    return {"fields": dict(inst["gold"]), "evidence": dict(inst["evidence"])}


# ---------------------------------------------------------------------------
# norm()
# ---------------------------------------------------------------------------


def test_norm_maps_none_and_empty_string_to_none():
    assert evaluate.norm(None) is None
    assert evaluate.norm("") is None


@pytest.mark.parametrize("blank", ["   ", "\t\n", "\u00a0"])
def test_whitespace_matches_empty_gold(blank):
    assert evaluate.norm(blank) is None
    assert evaluate.field_ok(None, blank)
    assert evaluate.field_ok("", blank)


def test_norm_preserves_booleans():
    assert evaluate.norm(True) is True
    assert evaluate.norm(False) is False


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (2, 2.0),
        (1.23456, 1.2346),
        (-1.23456, -1.2346),
        (0.00004, 0.0),
        (1.23454, 1.2345),
    ],
)
def test_norm_rounds_numbers_to_four_decimals(value, expected):
    out = evaluate.norm(value)
    assert out == expected
    assert isinstance(out, float)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("  Ship   the  NOTE, 1 ", "ship the note 1"),
        ("A,B", "ab"),
        ("Tab\tNew\nline", "tab new line"),
        ("Priya", "priya"),
    ],
)
def test_norm_collapses_whitespace_lowercases_and_drops_commas(value, expected):
    assert evaluate.norm(value) == expected


# ---------------------------------------------------------------------------
# field_ok()
# ---------------------------------------------------------------------------


def test_field_ok_compares_scalars_through_norm():
    assert evaluate.field_ok("Priya", "  priya ") is True
    assert evaluate.field_ok(1.23456, 1.2346) is True
    assert evaluate.field_ok(None, "") is True
    assert evaluate.field_ok("a", "b") is False


def test_field_ok_nested_lists():
    gold = [[1, 2], ["a", {"k": "v"}]]
    assert evaluate.field_ok(gold, [[1.0, 2.0], ["A", {"k": " V "}]]) is True
    assert evaluate.field_ok(gold, [[1.0, 2.0], ["A", {"k": "other"}]]) is False


def test_field_ok_rejects_mismatched_list_length():
    assert evaluate.field_ok([1, 2], [1]) is False
    assert evaluate.field_ok([1, 2], [1, 2, 3]) is False


def test_field_ok_rejects_non_list_prediction_for_a_list_gold():
    assert evaluate.field_ok([1], "1") is False
    assert evaluate.field_ok([1], None) is False


def test_field_ok_dict_requires_every_gold_key_and_ignores_extras():
    gold = {"a": 1, "b": "x"}
    assert evaluate.field_ok(gold, {"a": 1.0, "b": "X", "extra": 5}) is True
    assert evaluate.field_ok(gold, {"a": 1.0}) is False


def test_field_ok_rejects_non_dict_prediction_for_a_dict_gold():
    assert evaluate.field_ok({"a": 1}, ["a"]) is False


# ---------------------------------------------------------------------------
# score_instance()
# ---------------------------------------------------------------------------


def test_score_instance_fully_correct_row():
    inst = make_instance()
    out = evaluate.score_instance(inst, perfect_pred(inst))

    assert out["id"] == "t-1"
    assert out["subset"] == "meetings"
    assert out["level"] == "L1"
    assert out["correct"] is True
    assert (out["field_hits"], out["field_n"]) == (2, 2)
    assert (out["evidence_hits"], out["evidence_n"]) == (2, 2)
    assert (out["abstain_hits"], out["abstain_n"]) == (0, 0)
    assert out["false_answer"] is False


def test_score_instance_wrong_field_is_not_correct():
    inst = make_instance()
    pred = perfect_pred(inst)
    pred["fields"]["owner"] = "Bob"

    out = evaluate.score_instance(inst, pred)

    assert out["correct"] is False
    assert (out["field_hits"], out["field_n"]) == (1, 2)
    assert (out["evidence_hits"], out["evidence_n"]) == (2, 2)


def test_score_instance_evidence_span_missing_from_document():
    inst = make_instance(evidence={"decision": "acquire Acme 1", "owner": "Priya"})

    out = evaluate.score_instance(inst, perfect_pred(inst))

    assert (out["evidence_hits"], out["evidence_n"]) == (1, 2)
    assert out["correct"] is False


def test_score_instance_evidence_value_wrong():
    inst = make_instance()
    pred = perfect_pred(inst)
    pred["evidence"]["decision"] = "ship the offsite note 2"

    out = evaluate.score_instance(inst, pred)

    assert (out["evidence_hits"], out["evidence_n"]) == (1, 2)
    assert (out["field_hits"], out["field_n"]) == (2, 2)
    assert out["correct"] is False


@pytest.mark.parametrize("empty", [None, "", [], " \t\n"])
def test_score_instance_empty_abstain_field_counts_as_abstention(empty):
    inst = make_instance(abstain=["november_date"])
    pred = perfect_pred(inst)
    pred["fields"]["november_date"] = empty

    out = evaluate.score_instance(inst, pred)

    assert (out["abstain_hits"], out["abstain_n"]) == (1, 1)
    assert out["false_answer"] is False
    assert out["correct"] is True


def test_score_instance_missing_abstain_field_counts_as_abstention():
    inst = make_instance(abstain=["november_date"])

    out = evaluate.score_instance(inst, perfect_pred(inst))

    assert (out["abstain_hits"], out["abstain_n"]) == (1, 1)
    assert out["false_answer"] is False
    assert out["correct"] is True


@pytest.mark.parametrize("answer", ["1 November", 0, False, ","])
def test_score_instance_answered_abstain_field_sets_false_answer(answer):
    inst = make_instance(abstain=["november_date"])
    pred = perfect_pred(inst)
    pred["fields"]["november_date"] = answer

    out = evaluate.score_instance(inst, pred)

    assert (out["abstain_hits"], out["abstain_n"]) == (0, 1)
    assert out["false_answer"] is True
    assert out["correct"] is False


def test_score_instance_treats_missing_prediction_as_empty():
    inst = make_instance()

    out = evaluate.score_instance(inst, None)

    assert out["correct"] is False
    assert (out["field_hits"], out["field_n"]) == (0, 2)


# ---------------------------------------------------------------------------
# aggregate()
# ---------------------------------------------------------------------------


def test_aggregate_empty_rows():
    out = evaluate.aggregate([])

    assert out["primary_metric"] == "instance_accuracy"
    assert out["n"] == 0
    assert out["instance_accuracy"] is None
    assert out["field_accuracy"] is None
    assert out["evidence_accuracy"] is None
    assert out["abstention_accuracy"] is None
    assert out["false_answer_rate"] is None
    assert out["by_subset"] == {}
    assert out["by_level"] == {}


def test_aggregate_block_rates():
    good = make_instance(instance_id="a")
    bad = make_instance(instance_id="b")
    bad_pred = perfect_pred(bad)
    bad_pred["fields"]["owner"] = "Bob"
    rows = [evaluate.score_instance(good, perfect_pred(good)), evaluate.score_instance(bad, bad_pred)]

    out = evaluate.aggregate(rows)

    assert out["n"] == 2
    assert out["instance_accuracy"] == 0.5
    assert out["field_accuracy"] == 0.75  # 3 of 4 fields
    assert out["evidence_accuracy"] == 1.0
    assert out["abstention_accuracy"] is None  # no abstain fields at all
    assert out["false_answer_rate"] == 0.0


def test_aggregate_rates_are_none_when_the_denominator_is_zero():
    inst = make_instance(evidence={}, abstain=[])
    rows = [evaluate.score_instance(inst, perfect_pred(inst))]

    out = evaluate.aggregate(rows)

    assert out["instance_accuracy"] == 1.0
    assert out["evidence_accuracy"] is None
    assert out["abstention_accuracy"] is None


def test_aggregate_groups_by_subset_and_level():
    rows = []
    for instance_id, subset, level in (("a", "meetings", "L1"), ("b", "finance", "L2")):
        inst = make_instance(instance_id=instance_id, subset=subset, level=level)
        rows.append(evaluate.score_instance(inst, perfect_pred(inst)))

    out = evaluate.aggregate(rows)

    assert sorted(out["by_subset"]) == ["finance", "meetings"]
    assert sorted(out["by_level"]) == ["L1", "L2"]
    assert out["by_subset"]["meetings"]["n"] == 1
    assert out["by_subset"]["meetings"]["instance_accuracy"] == 1.0
    assert out["by_level"]["L2"]["n"] == 1
    assert out["by_level"]["L2"]["field_accuracy"] == 1.0


def test_aggregate_counts_false_answers():
    inst = make_instance(abstain=["november_date"])
    pred = perfect_pred(inst)
    pred["fields"]["november_date"] = "1 November"
    rows = [evaluate.score_instance(inst, pred)]

    out = evaluate.aggregate(rows)

    assert out["false_answer_rate"] == 1.0
    assert out["abstention_accuracy"] == 0.0
    assert out["instance_accuracy"] == 0.0


# ---------------------------------------------------------------------------
# load_split() / main()
# ---------------------------------------------------------------------------


def test_load_split_parses_embedded_json():
    rows = evaluate.load_split()

    assert len(rows) == 140
    assert isinstance(rows[0]["gold"], dict)
    assert isinstance(rows[0]["evidence"], dict)
    assert isinstance(rows[0]["abstain"], list)


def test_main_without_args_runs_the_ceiling_replay(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["evaluate.py"])

    evaluate.main()
    out = json.loads(capsys.readouterr().out)

    assert out["system"] == "ceiling"
    assert out["primary_metric"] == "instance_accuracy"
    assert out["n"] == 140
    assert out["instance_accuracy"] == 1.0
    assert out["field_accuracy"] == 1.0
    assert out["evidence_accuracy"] == 1.0
    assert len(out["by_subset"]) == 7
    assert len(out["by_level"]) == 4


def test_main_with_prediction_file_scores_below_one(tmp_path, monkeypatch, capsys):
    data = evaluate.load_split()
    preds = {r["instance_id"]: {"fields": r["gold"], "evidence": r["evidence"]} for r in data}
    wrong_id = data[0]["instance_id"]
    first_key = next(iter(data[0]["gold"]))
    preds[wrong_id]["fields"][first_key] = "__wrong__"
    path = tmp_path / "system-a.json"
    path.write_text(json.dumps(preds), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["evaluate.py", str(path)])

    evaluate.main()
    out = json.loads(capsys.readouterr().out)

    assert out["system"] == "system-a"
    assert out["n"] == 140
    assert out["instance_accuracy"] == round(139 / 140, 4)
    assert out["instance_accuracy"] < 1.0


def test_main_missing_instance_id_falls_through_to_none(tmp_path, monkeypatch, capsys):
    data = evaluate.load_split()
    preds = {r["instance_id"]: {"fields": r["gold"], "evidence": r["evidence"]} for r in data}
    missing_id = data[0]["instance_id"]
    del preds[missing_id]
    path = tmp_path / "partial.json"
    path.write_text(json.dumps(preds), encoding="utf-8")

    seen = {}
    real_score = evaluate.score_instance

    def spy(inst, pred):
        seen[inst["instance_id"]] = pred
        return real_score(inst, pred)

    monkeypatch.setattr(evaluate, "score_instance", spy)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", str(path)])

    evaluate.main()
    out = json.loads(capsys.readouterr().out)

    assert seen[missing_id] is None
    assert out["n"] == 140
    assert out["instance_accuracy"] == round(139 / 140, 4)
