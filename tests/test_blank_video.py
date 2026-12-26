"""blank-video: black, frozen and undecodable camera footage. Needs PyAV."""

from __future__ import annotations

import numpy as np
import pytest

av = pytest.importorskip("av")

from kinema.checks import ALL_CHECKS, CheckConfig, Severity  # noqa: E402
from kinema.dataset import load_dataset  # noqa: E402
from kinema.fixtures.synth import make_dataset  # noqa: E402

from test_visual import EPISODES, LEN, SIZE, _write_videos  # noqa: E402

CHECKS = {c.id: c for c in ALL_CHECKS}


def _moving(ep: int, i: int) -> np.ndarray:
    rng = np.random.default_rng(ep * 1000 + i // 3)
    return rng.integers(60, 230, (8, 8)).repeat(8, 0).repeat(8, 1).astype(np.uint8)


def _run(tmp_path, frame_fn, check="blank-video"):
    root = make_dataset(tmp_path / "ds", episodes=EPISODES)
    _write_videos(root, frame_fn, per_frame=True)
    return CHECKS[check].run(load_dataset(str(root)), CheckConfig(video=True))


def _kinds(res):
    return {f.details["kind"]: (f.severity, f.details["episodes"]) for f in res.findings}


def test_moving_footage_passes(tmp_path):
    res = _run(tmp_path, _moving)
    assert not res.skipped and res.findings == []


def test_black_and_frozen_episodes_fail(tmp_path):
    def frame(ep, i):
        if ep == 1:
            return np.zeros((SIZE, SIZE), dtype=np.uint8)
        return _moving(ep, 0 if ep == 2 else i)

    kinds = _kinds(_run(tmp_path, frame))
    assert kinds == {"black": (Severity.FAIL, [1]), "frozen": (Severity.FAIL, [2])}


def test_partial_black_and_freeze_warn(tmp_path):
    def frame(ep, i):
        if ep == 3 and i >= LEN // 2:
            return np.zeros((SIZE, SIZE), dtype=np.uint8)
        return _moving(ep, min(i, LEN // 3) if ep == 4 else i)

    kinds = _kinds(_run(tmp_path, frame))
    assert kinds == {"part-black": (Severity.WARN, [3]), "part-frozen": (Severity.WARN, [4])}


def test_black_everywhere_is_a_warning_billed_once(tmp_path):
    def black(ep, i):
        return np.zeros((SIZE, SIZE), dtype=np.uint8)

    res = _run(tmp_path, black)
    assert res.verdict == Severity.WARN
    ctx = load_dataset(str(tmp_path / "ds"))
    assert CHECKS["visual-quality"].run(ctx, CheckConfig(video=True)).findings == []


def test_needs_video_flag(tmp_path):
    root = make_dataset(tmp_path / "ds", episodes=4)
    res = CHECKS["blank-video"].run(load_dataset(str(root)), CheckConfig())
    assert res.skipped and res.skip_reason.startswith("pass --video")
