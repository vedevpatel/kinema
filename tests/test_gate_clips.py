"""kinema gate --clips-dir: evidence clips cut from a local dataset's own video."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from kinema.cli import main
from kinema.fixtures.synth import make_dataset

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _real_videos(root):
    for mp4 in root.glob("videos/**/*.mp4"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc=duration=40:size=160x120:rate=10", "-pix_fmt", "yuv420p", str(mp4)],
                       check=True)


def test_gate_writes_clip_for_flagged_episode(tmp_path, capsys):
    root = make_dataset(tmp_path / "d", episodes=10, defects=["stuck-actuator"],
                        cameras=["observation.images.top"])
    _real_videos(root)
    clips = tmp_path / "clips"
    md = tmp_path / "summary.md"
    code = main(["gate", str(root), "--clips-dir", str(clips), "--markdown", str(md)])
    assert code == 0  # no baseline: records nothing, never fails the run
    files = list(clips.glob("*.mp4"))
    assert files, capsys.readouterr()
    assert files[0].stat().st_size > 1000
    assert "Evidence clips" in md.read_text()


def test_gate_without_video_writes_no_clips_and_still_runs(tmp_path):
    root = make_dataset(tmp_path / "d", episodes=10, defects=["stuck-actuator"])
    clips = tmp_path / "clips"
    assert main(["gate", str(root), "--clips-dir", str(clips)]) == 0
    assert not clips.exists()
