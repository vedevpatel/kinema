"""Tests for `kinema gate`: the CI gate comparison and CLI wiring.

The pure diff tests build report dicts by hand. The end-to-end tests use
the synthetic fixture (offline, deterministic).
"""

from __future__ import annotations

import json

from kinema.cli import main
from kinema.fixtures.synth import make_dataset
from kinema.gate import baseline_from_report, diff_reports, render_gate_summary


def _current(verdicts, score=100):
    return {
        "source": "unit",
        "score_model": "tiered-v3",
        "score": score,
        "verdict": "FAIL" if "FAIL" in verdicts.values() else "PASS",
        "checks": [
            {"id": cid, "title": cid, "verdict": v, "skipped": v == "SKIP",
             "skip_reason": "", "summary": "", "details": {}, "findings": []}
            for cid, v in verdicts.items()
        ],
    }


def _baseline(verdicts, score=100, engine="0.1.2"):
    return {
        "gate_baseline": 1,
        "source": "unit",
        "engine_version": engine,
        "score_model": "tiered-v3",
        "score": score,
        "max_episodes": 50,
        "verdicts": verdicts,
    }


def test_new_fail_fails_gate():
    d = diff_reports(_baseline({"a": "PASS"}), _current({"a": "FAIL"}, score=75),
                     engine_version="0.1.2")
    assert not d.passed
    assert d.new_fails == ["a"]
    assert any(r == {"check": "a", "was": "PASS", "now": "FAIL"} for r in d.regressions)


def test_inherited_fail_passes():
    d = diff_reports(_baseline({"a": "FAIL"}, score=75), _current({"a": "FAIL"}, score=75),
                     engine_version="0.1.2")
    assert d.passed
    assert d.new_fails == []


def test_score_regression_tolerance():
    base = _baseline({"a": "WARN"}, score=90)
    cur = _current({"a": "WARN"}, score=85)
    assert not diff_reports(base, cur, engine_version="0.1.2", score_tolerance=0).passed
    assert diff_reports(base, cur, engine_version="0.1.2", score_tolerance=5).passed
    assert diff_reports(base, cur, engine_version="0.1.2", score_tolerance=10).passed


def test_warn_movement_reported_not_failed_by_default():
    base = _baseline({"a": "PASS"}, score=100)
    cur = _current({"a": "WARN"}, score=100)
    d = diff_reports(base, cur, engine_version="0.1.2")
    assert d.passed
    assert d.new_warns == ["a"]
    strict = diff_reports(base, cur, engine_version="0.1.2", fail_on_new_warn=True)
    assert not strict.passed


def test_new_check_fail_counts_as_new_fail():
    d = diff_reports(_baseline({"a": "PASS"}), _current({"a": "PASS", "b": "FAIL"}, score=75),
                     engine_version="0.1.2")
    assert not d.passed
    assert d.new_fails == ["b"]
    assert any("new check" in n for n in d.notes)


def test_skip_is_not_a_verdict():
    # baseline FAIL that skips now: gate passes, but the summary must say so
    d = diff_reports(_baseline({"a": "FAIL"}, score=75), _current({"a": "SKIP"}, score=100),
                     engine_version="0.1.2")
    assert d.passed
    assert any("did not run" in n for n in d.notes)
    # baseline SKIP that FAILs now: a real new finding, fails the gate
    d2 = diff_reports(_baseline({"a": "SKIP"}, score=100), _current({"a": "FAIL"}, score=75),
                      engine_version="0.1.2")
    assert not d2.passed
    assert d2.new_fails == ["a"]


def test_engine_change_noted_not_failed():
    d = diff_reports(_baseline({"a": "PASS"}, engine="0.1.1"), _current({"a": "PASS"}),
                     engine_version="0.1.2")
    assert d.passed
    assert any("0.1.1" in n for n in d.notes)


def test_removed_check_noted():
    d = diff_reports(_baseline({"a": "PASS", "b": "WARN"}), _current({"a": "PASS"}),
                     engine_version="0.1.2")
    assert d.passed
    assert any("no longer runs" in n for n in d.notes)


def test_summary_renders_both_outcomes():
    failing = diff_reports(_baseline({"a": "PASS"}), _current({"a": "FAIL"}, score=75),
                           engine_version="0.1.2")
    md = render_gate_summary(failing, _current({"a": "FAIL"}, score=75), baseline_path="b.json")
    assert "FAILED" in md and "`a`" in md
    passing = diff_reports(_baseline({"a": "PASS"}), _current({"a": "PASS"}),
                           engine_version="0.1.2")
    md2 = render_gate_summary(passing, _current({"a": "PASS"}), baseline_path="b.json")
    assert "PASSED" in md2


def test_gate_cli_end_to_end(tmp_path):
    clean = tmp_path / "clean"
    broken = tmp_path / "broken"
    make_dataset(clean, episodes=24)
    make_dataset(broken, episodes=24, defects=["nan"])
    baseline = tmp_path / "baseline.json"
    summary = tmp_path / "summary.md"
    result = tmp_path / "result.json"

    # record the baseline on the clean dataset
    assert main(["gate", str(clean), "--write-baseline", str(baseline),
                 "--markdown", str(summary)]) == 0
    assert baseline.exists()
    assert "Baseline recorded" in summary.read_text()

    # same dataset against its own baseline passes
    assert main(["gate", str(clean), "--baseline", str(baseline),
                 "--json", str(result)]) == 0
    payload = json.loads(result.read_text())
    assert payload["passed"] is True
    assert payload["new_fails"] == []

    # the defective dataset fails the gate with the nan check named
    assert main(["gate", str(broken), "--baseline", str(baseline),
                 "--json", str(result), "--markdown", str(summary)]) == 1
    payload = json.loads(result.read_text())
    assert payload["passed"] is False
    assert "nan-and-normalization" in payload["new_fails"]
    assert "FAILED" in summary.read_text()


def test_gate_cli_no_baseline_is_audit_only(tmp_path):
    clean = tmp_path / "clean"
    make_dataset(clean, episodes=24)
    result = tmp_path / "result.json"
    assert main(["gate", str(clean), "--json", str(result)]) == 0
    assert json.loads(result.read_text())["passed"] is None


def test_gate_cli_rejects_non_baseline_json(tmp_path):
    clean = tmp_path / "clean"
    make_dataset(clean, episodes=24)
    bogus = tmp_path / "bogus.json"
    bogus.write_text(json.dumps({"not": "a baseline"}))
    assert main(["gate", str(clean), "--baseline", str(bogus)]) == 2


def test_baseline_round_trip(tmp_path):
    clean = tmp_path / "clean"
    make_dataset(clean, episodes=24)
    baseline = tmp_path / "baseline.json"
    assert main(["gate", str(clean), "--write-baseline", str(baseline)]) == 0
    data = json.loads(baseline.read_text())
    assert data["gate_baseline"] == 1
    assert data["verdicts"]
    assert data["engine_version"]
    # baseline_from_report accepts the same dict shape it writes
    again = baseline_from_report(
        {"source": data["source"], "score_model": data["score_model"],
         "score": data["score"],
         "checks": [{"id": k, "verdict": v} for k, v in data["verdicts"].items()]},
        engine_version=data["engine_version"], max_episodes=50,
    )
    assert again["verdicts"] == data["verdicts"]
