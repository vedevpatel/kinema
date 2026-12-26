"""Misses proven by the 2026-12-26 audit: split action columns left every
action check unrun, and truncated or empty videos scored 100."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kinema.cli import main
from kinema.dataset import load_dataset
from kinema.fixtures.synth import make_dataset

av = pytest.importorskip("av")

PARTS = ("left_arm", "right_arm", "left_gripper")


def _split(root, extra_action=None):
    """Rewrite a synth dataset into the per-body-part layout."""
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    dim = info["features"]["action"]["shape"][0]
    spans = {"left_arm": (0, 2), "right_arm": (2, dim - 1), "left_gripper": (dim - 1, dim)}
    for f in (root / "data").rglob("*.parquet"):
        t = pq.read_table(f)
        for key in ("action", "observation.state"):
            full = np.asarray(t.column(key).to_pylist())
            t = t.drop_columns([key])
            for part, (a, b) in spans.items():
                t = t.append_column(f"{key}.{part}", pa.array(full[:, a:b].tolist()))
        pq.write_table(t, f)
    for key in ("action", "observation.state"):
        feat = info["features"].pop(key)
        for part, (a, b) in spans.items():
            info["features"][f"{key}.{part}"] = {**feat, "shape": [b - a], "names": None}
    if extra_action:
        info["features"][extra_action] = {"dtype": "float32", "shape": [1], "names": None}
    info_path.write_text(json.dumps(info))


def _check(root, tmp_path, *args):
    out = tmp_path / "report.json"
    main(["check", str(root), "--json", str(out), *args])
    d = json.loads(out.read_text())
    return d, {c["id"]: c for c in d["checks"]}


def test_split_columns_are_joined_in_order(tmp_path):
    root = tmp_path / "ds"
    make_dataset(root)
    whole = load_dataset(str(root))
    _split(root)
    parts = load_dataset(str(root))
    assert np.array_equal(whole.action, parts.action)
    assert np.array_equal(whole.state, parts.state)
    assert parts.action_names[0] == "left_arm.0" and "gripper" in parts.action_names[-1]
    assert parts.unread_columns == []


def test_stuck_joint_in_a_split_dataset_is_found(tmp_path):
    root = tmp_path / "ds"
    make_dataset(root, defects=["stuck-actuator"])
    _, whole = _check(root, tmp_path)
    assert whole["stuck-actuator"]["verdict"] == "WARN"
    _split(root)
    d, parts = _check(root, tmp_path)
    assert parts["stuck-actuator"]["verdict"] == "WARN"
    assert d["partial"] is False


def test_unread_action_columns_keep_the_report_partial(tmp_path):
    root = tmp_path / "ds"
    make_dataset(root)
    _split(root, extra_action="action.left_leg")
    d, checks = _check(root, tmp_path)
    assert not checks["stuck-actuator"]["skipped"]
    assert d["partial"] and d["unread_columns"] == ["action.left_leg"]
    assert "unread-action-columns" in d["unchecked"]


def _write_video(path, frames, fps):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=int(fps))
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        for i in range(frames):
            img = np.full((64, 64, 3), (i * 7) % 200 + 20, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def _with_videos(tmp_path, scale):
    root = tmp_path / "ds"
    make_dataset(root, cameras=["top"])
    fps = json.loads((root / "meta" / "info.json").read_text())["fps"]
    ctx = load_dataset(str(root))
    ends: dict = {}
    for per_cam in ctx.video_segments.values():
        for _, file_idx, _, t1 in per_cam.values():
            ends[file_idx] = max(ends.get(file_idx, 0.0), t1)
    files = sorted(root.rglob("*.mp4"))
    assert len(files) == len(ends)
    for file_idx, path in zip(sorted(ends), files):
        _write_video(path, int(round(ends[file_idx] * fps) * scale), fps)
    return root


def test_complete_videos_pass(tmp_path):
    _, checks = _check(_with_videos(tmp_path, 1.0), tmp_path)
    assert checks["dropped-frames"]["verdict"] == "PASS"


@pytest.mark.parametrize("flags", [(), ("--video",)])
def test_half_length_video_fails(tmp_path, flags):
    d, checks = _check(_with_videos(tmp_path, 0.5), tmp_path, *flags)
    assert checks["dropped-frames"]["verdict"] == "FAIL"
    assert d["score"] < 100


def test_empty_video_fails(tmp_path):
    root = _with_videos(tmp_path, 1.0)
    for path in root.rglob("*.mp4"):
        path.write_bytes(b"")
    _, checks = _check(root, tmp_path)
    assert checks["dropped-frames"]["verdict"] == "FAIL"
