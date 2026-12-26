"""Regressions from the 2026-12-26 audit: three false FAILs and perfect scores
on datasets whose action checks never ran. Each fix is paired with the real
defect it must still catch."""

from __future__ import annotations

from types import SimpleNamespace
import json

import numpy as np
import pytest

from kinema.checks import timestamps
from kinema.checks.base import CheckConfig, CheckResult, Finding, Severity
from kinema.checks.calibration import CalibrationDriftCheck
from kinema.checks.stats_drift import std_floored
from kinema.checks.timestamps import DroppedFramesCheck
from kinema.report import DatasetReport, render_markdown, report_to_dict, rescore_report_dict


def _frames(rows: int, hz: float, segment_s: float, fps: float = 30.0):
    t = np.arange(rows) / hz
    return SimpleNamespace(
        fps=fps, present_columns=None, null_counts={}, unreadable_files=[],
        duplicate_episode_ids={}, episode_ids_by_position=None,
        frame_index=np.arange(rows), timestamp=t,
        video_segments={0: {"cam": (0, 0, 0.0, segment_s)}},
        episode_ids=lambda: [0], rows_for=lambda ep: np.arange(rows),
        meta_for=lambda ep: None,
    )


def _dropped(ctx):
    return DroppedFramesCheck().run(ctx, CheckConfig())


@pytest.mark.parametrize("hz", [90.0, 10.0])
def test_wrong_declared_fps_is_not_a_short_or_long_video(hz):
    res = _dropped(_frames(900, hz, 900 / hz))
    assert res.verdict == Severity.INFO
    assert "declared 30 fps" in res.findings[0].message


@pytest.mark.parametrize("hz,segment_s", [
    (30.0, 10.0),   # honest fps, video covers a third of the episode
    (90.0, 4.0),    # wrong fps AND the video stops early
])
def test_truncated_video_still_fails(hz, segment_s):
    assert _dropped(_frames(900, hz, segment_s)).verdict == Severity.FAIL


def _shared_file(short: dict, rows: int = 90, fps: float = 30.0, n_eps: int = 3):
    """Episodes back to back in one MP4; `short` maps episode -> missing frames."""
    segments, start = {}, 0
    for ep in range(n_eps):
        end = start + rows - short.get(ep, 0)
        segments[ep] = {"cam": (0, 0, start / fps, end / fps)}
        start = end
    return SimpleNamespace(
        fps=fps, present_columns=None, null_counts={}, unreadable_files=[],
        duplicate_episode_ids={}, episode_ids_by_position=None,
        frame_index=np.tile(np.arange(rows), n_eps), timestamp=np.tile(np.arange(rows) / fps, n_eps),
        video_segments=segments, episode_ids=lambda: list(range(n_eps)),
        rows_for=lambda ep: np.arange(ep * rows, (ep + 1) * rows), meta_for=lambda ep: None,
    )


@pytest.mark.parametrize("short,says,never_says", [
    ({0: 2}, "returns the next episode's frames, with no error", "fail"),
    ({2: 2}, "loading the rows past the segment end fails", "no error"),
    ({0: 2, 2: 2}, "with no error (1 of 2 episodes)", "frames, with no error"),
    ({0: 1}, "returns the next episode's frames, with no error", "fail"),
    ({2: 1}, "loading the rows past the segment end fails", "no error"),
])
def test_short_segment_says_what_the_loader_does(short, says, never_says):
    res = _dropped(_shared_file(short))
    assert res.verdict == Severity.FAIL
    (message,) = [f.message for f in res.findings if f.severity == Severity.FAIL]
    assert says in message and never_says not in message


def test_rows_stamped_slightly_fast_are_not_one_frame_short():
    """1000 rows at 30.03 Hz span 999.0 frames of a declared 30 fps: the
    rounding says one short, but every lookup still lands inside the segment."""
    ctx = _shared_file({}, rows=1000)
    ctx.timestamp = np.tile(np.arange(1000) / 30.03, 3)
    ctx.video_segments = {ep: {"cam": (0, 0, ep * 1000 / 30.03, (ep + 1) * 1000 / 30.03)}
                          for ep in range(3)}
    assert DroppedFramesCheck().run(ctx, CheckConfig()).verdict < Severity.WARN


@pytest.mark.parametrize("frames,fails", [(90, False), (89, True)])
def test_one_frame_short_video_file_fails(monkeypatch, frames, fails):
    ctx = _shared_file({})
    ctx.video_segments, ctx.root = {}, "unused"
    counted = {(ep, "cam"): frames for ep in range(3)}
    monkeypatch.setattr(timestamps, "count_video_frames", lambda _: (counted, []))
    assert (DroppedFramesCheck().run(ctx, CheckConfig()).verdict == Severity.FAIL) == fails


def _calib(scale: float, offset: float, joint_scale: float = 1.0):
    """Six joints; the last barely moves (amplitude `scale`) and reads `offset` away."""
    rng = np.random.default_rng(0)
    n = 3000
    phase = np.repeat(rng.uniform(-1, 1, (n // 30, 6)), 30, axis=0)
    action = phase * joint_scale
    action[:, 5] = 0.65 + phase[:, 5] * scale
    state = action.copy()
    state[:, 5] += offset
    names = [f"joint{i}" for i in range(6)]
    ctx = SimpleNamespace(
        state=state, action=action, state_names=names, action_names=names, fps=30.0,
        info={}, stats={}, episode_ids=lambda: list(range(10)),
        rows_for=lambda ep: np.arange(ep * 300, ep * 300 + 300),
    )
    return CalibrationDriftCheck().run(ctx, CheckConfig())


def test_noise_on_a_barely_commanded_joint_is_not_drift():
    res = _calib(scale=0.0006, offset=-0.0015)
    assert res.verdict < Severity.WARN
    assert any(f.details.get("kind") == "barely-commanded" for f in res.findings)


def test_parked_joint_reading_far_from_its_command_still_fails():
    assert _calib(scale=0.0006, offset=0.3).verdict == Severity.FAIL


def test_small_unit_channel_with_a_real_offset_still_fails():
    # 0.05 native units is far under 1% of a degree-scaled joint, but not noise
    assert _calib(scale=0.0006, offset=0.05, joint_scale=100.0).verdict == Severity.FAIL


def test_a_mild_rate_mismatch_keeps_the_old_verdict():
    # 7% off the declared fps: timestamp-grid says nothing, so do not go quiet
    assert _dropped(_frames(900, 28.0, 900 / 28.0)).verdict == Severity.WARN


def test_offset_on_a_driven_joint_still_fails():
    assert _calib(scale=0.5, offset=0.3).verdict == Severity.FAIL


def test_std_floor_is_narrow():
    actual = np.array([1.0e-5, 5.9e-4, 1.0e-5, 0.5, 1.0e-5])
    stored = np.array([1.0e-3, 1.1628e-3, 0.05, 1.0e-3, 1.0e-5])
    # floor; re-aggregated floor; inflated std; live channel; honest tiny std
    assert std_floored(actual, stored).tolist() == [True, True, False, False, False]


def _report(*results):
    return DatasetReport("d", "v3.0", 1, 10, 30.0, results=list(results))


def test_blind_action_checks_make_the_report_partial():
    rep = _report(
        CheckResult("idle-segments", "i", skipped=True, skip_reason="action column missing"),
        CheckResult("reward-done", "r", skipped=True, skip_reason="no reward/done fields"),
    )
    d = report_to_dict(rep)
    assert d["partial"] and d["unchecked"] == ["idle-segments"]
    assert "partial, not ranked" in render_markdown(rep)
    assert "100/100" not in render_markdown(rep)
    # a stored report from before the flag existed gets it on rescore
    del d["partial"], d["unchecked"]
    assert rescore_report_dict(d)["partial"] is True


def test_ordinary_skips_stay_ranked():
    rep = _report(CheckResult("visual-quality", "v", skipped=True,
                              skip_reason="pass --video to run"),
                  CheckResult("x", "x", findings=[Finding("x", Severity.WARN, "w")]))
    assert report_to_dict(rep)["partial"] is False
    assert f"{rep.score}/100" in render_markdown(rep)


def test_board_lists_partial_rows_after_scored_rows():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import leaderboard

    def row(name, result):
        return {"id": name, "slug": name.replace("/", "-"), "downloads": 1,
                "report": report_to_dict(_report(result))}

    html = leaderboard.render_index([
        row("o/blind", CheckResult("idle-segments", "i", skipped=True,
                                   skip_reason="action column missing")),
        row("o/warned", CheckResult("x", "x", findings=[Finding("x", Severity.WARN, "w")])),
    ], "now")
    assert html.index("o/warned") < html.index("o/blind")
    assert ">partial</span>" in html
    assert "<tr><td>1</td><td><a href='d/o-warned" in html
    assert "<tr><td>-</td><td><a href='d/o-blind" in html


def test_synth_dataset_with_split_actions_is_partial(tmp_path):
    import pyarrow.parquet as pq

    from kinema.cli import main
    from kinema.fixtures.synth import make_dataset

    root = tmp_path / "ds"
    make_dataset(root)
    for f in (root / "data").rglob("*.parquet"):
        table = pq.read_table(f)
        pq.write_table(table.rename_columns(
            ["action.left_arm" if c == "action" else c for c in table.column_names]), f)
    info = root / "meta" / "info.json"
    info.write_text(info.read_text().replace('"action"', '"action.left_arm"'))
    out = tmp_path / "r.json"
    main(["check", str(root), "--json", str(out)])
    d = json.loads(out.read_text())
    assert d["partial"] and "stuck-actuator" in d["unchecked"]
