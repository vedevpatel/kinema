"""Regressions for the open items of the 2026-12-26 audits."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_leaderboard import _load_leaderboard
from test_rlds import SHARD, _dataset

from kinema.checks.base import CheckConfig, Severity
from kinema.checks.rlds_checks import rlds_mirror_drift, rlds_shard_inventory
from kinema.checks.stats_drift import _fmt
from kinema.checks.timestamps import TimestampGridCheck
from kinema.gate import diff_reports


def _mcap(path, order, names=("a", "b", "c")):
    writer = pytest.importorskip("mcap.writer")
    with open(path, "wb") as fh:
        w = writer.Writer(fh)
        w.start()
        sid = w.register_schema(name="JointState", encoding="jsonschema", data=b"{}")
        ids = [w.register_channel(topic=t, message_encoding="json", schema_id=sid)
               for t in ("/joint_states", "/leader/joint_states")]
        for i in range(40):
            t = 10**12 + i * 50_000_000
            pos = [i * 0.01, 5 + i * 0.01, 10 + i * 0.01]
            msg = {"name": [names[j] for j in order], "position": [pos[j] for j in order]}
            for cid in ids:
                w.add_message(cid, log_time=t, publish_time=t, data=json.dumps(msg).encode())
        w.finish()


def test_mcap_files_with_different_joint_order_are_lined_up(tmp_path):
    from kinema.dataset import load_dataset

    _mcap(tmp_path / "ep0.mcap", [0, 1, 2])
    _mcap(tmp_path / "ep1.mcap", [2, 1, 0])
    ctx = load_dataset(str(tmp_path))
    for values in (ctx.state, ctx.action):
        assert np.allclose(values[:40], values[40:])


def test_mcap_files_with_different_joint_names_are_refused(tmp_path):
    from kinema.dataset import DatasetError, load_dataset

    _mcap(tmp_path / "ep0.mcap", [0, 1, 2])
    _mcap(tmp_path / "ep1.mcap", [0, 1, 2], names=("a", "b", "other"))
    with pytest.raises((DatasetError, ValueError), match="cannot be lined up"):
        load_dataset(str(tmp_path))


def _sized(num_bytes, records=2):
    info = {"splits": [{"name": "train", "shardLengths": [str(records)], "numBytes": str(num_bytes)}]}
    name = "prefix/x-train.tfrecord-00000-of-00001"
    return _dataset(info=info, shards=[(name, SHARD.stat().st_size)])


@pytest.mark.parametrize("delta,severity", [(0, None), (1000, Severity.FAIL), (-10, Severity.WARN)])
def test_shard_bytes_against_declared(delta, severity):
    exact = SHARD.stat().st_size - 2 * 16
    found = rlds_shard_inventory(_sized(exact + delta)).findings
    assert [f.severity for f in found] == ([] if severity is None else [severity])


def test_metadata_only_mirror_is_not_drift():
    info = {"splits": [{"name": "train", "shardLengths": ["2"]}]}
    name = "prefix/x-train.tfrecord-00000-of-00001"
    ds = _dataset(info=info, shards=[(name, 100)])
    res = rlds_mirror_drift(ds, _dataset(info=info, shards=[]), "other")
    assert [f.severity for f in res.findings] == [Severity.INFO]


@pytest.mark.parametrize("now,passed", [("INFO", True), ("WARN", False)])
def test_fail_on_new_warn_ignores_pass_to_info(now, passed):
    def report(verdict):
        return {"score": 100, "score_model": "m", "checks": [{"id": "a", "verdict": verdict}]}
    base = {"verdicts": {"a": "PASS"}, "score": 100, "score_model": "m"}
    diff = diff_reports(base, report(now), engine_version="x", fail_on_new_warn=True)
    assert diff.passed is passed


def test_enormous_errors_print_a_bound():
    assert _fmt("std", 1e300) == "more than 10000%"
    assert _fmt("max", 1e250) == "more than 10000% of the range"
    assert _fmt("std", 0.5) == "50.0%"


def test_timestamp_summary_omits_a_zero_spacing_figure():
    t = np.tile(np.arange(10) / 10.0, 3)
    t[25] = t[24]  # a repeated stamp in episode 2 only
    ctx = SimpleNamespace(
        present_columns={"timestamp"}, fps=10.0, info={"features": {}}, timestamp=t,
        total_episodes=3, episode_ids=lambda: [0, 1, 2],
        rows_for=lambda ep: np.arange(ep * 10, ep * 10 + 10))
    summary = TimestampGridCheck().run(ctx, CheckConfig()).summary
    assert summary == "1/3 episodes flagged; 1 with timestamps that repeat or go backwards"


class _Response(io.BytesIO):
    def __init__(self, body, length):
        super().__init__(body)
        self.headers = {"Content-Length": str(length)}


class _Dropped(_Response):
    def read(self, *args):
        chunk = super().read(*args)
        if not chunk:
            raise ConnectionResetError("dropped")
        return chunk


@pytest.mark.parametrize("response", [_Response(b"half", 100), _Dropped(b"half", 100)])
def test_broken_classic_download_leaves_no_file(tmp_path, monkeypatch, response):
    lb = _load_leaderboard()
    response.seek(0)
    monkeypatch.setattr("urllib.request.urlopen", lambda req: response)
    with pytest.raises(OSError):
        lb._classic_resolve_download("o/r", "videos/a.mp4", tmp_path)
    assert not list(tmp_path.rglob("*.*"))


def test_complete_classic_download_lands(tmp_path, monkeypatch):
    lb = _load_leaderboard()
    monkeypatch.setattr("urllib.request.urlopen", lambda req: _Response(b"all", 3))
    lb._classic_resolve_download("o/r", "videos/a.mp4", tmp_path)
    assert [p.name for p in tmp_path.rglob("*.*")] == ["a.mp4"]


def test_dropped_transfer_is_not_blamed_on_the_dataset(tmp_path, monkeypatch):
    import huggingface_hub
    lb = _load_leaderboard()

    def xet_404(*a, **k):
        raise RuntimeError("File reconstruction error: 404")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", xet_404)
    monkeypatch.setattr("urllib.request.urlopen", lambda req: _Response(b"half", 100))
    with pytest.raises(ConnectionError):
        lb._hub_download("o/r", "data/a.parquet", tmp_path)
