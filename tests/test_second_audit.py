"""Second audit, 26 Dec: false calibration FAIL on open/close commands, a dead
follower behind generic joint names, and audits that covered less than they said."""

import json

import numpy as np
import pytest

from kinema.cli import main
from kinema.diagnose import run_checks, summarize_report

h5py = pytest.importorskip("h5py")


def _traj(n, d, seed):
    t = np.arange(n) / 50
    noise = np.random.default_rng(seed).normal(0, 0.002, (n, d))
    return np.stack([np.sin(t * (1 + j * 0.3) + seed + j) for j in range(d)], 1) + noise


def _hdf5(path, edit=lambda i, a, s: None, n=12, joints=6):
    path.mkdir()
    for i in range(n):
        action = _traj(200, joints, i)
        state = np.vstack([action[:1], action[:-1]])
        edit(i, action, state)
        with h5py.File(path / f"episode_{i:02d}.hdf5", "w") as f:
            f["action"], f["observations/qpos"] = action, state
            f.attrs["fps"] = 50
    return str(path)


def _check(source, capsys, *extra):
    main(["check", source, "--json", *extra])
    return json.loads(capsys.readouterr().out)


def _result(report, check_id):
    return next(c for c in report["checks"] if c["id"] == check_id)


@pytest.mark.parametrize("bad", [3, 12])
def test_dead_follower_with_generic_names(tmp_path, capsys, bad):
    def freeze(i, a, s):
        if i < bad:
            s[:, 2] = s[0, 2] if bad == 12 else 0.5

    stuck = _result(_check(_hdf5(tmp_path / "d", freeze), capsys), "stuck-actuator")
    assert stuck["verdict"] == "WARN"
    assert [f["details"]["joint"] for f in stuck["findings"]] == [2]


def test_state_padding_in_another_space_is_not_a_dead_follower(tmp_path, capsys):
    def unrelated(i, a, s):
        s[:] = _traj(len(s), s.shape[1], 100 + i)
        s[:, 2] = 0.0

    assert _result(_check(_hdf5(tmp_path / "d", unrelated), capsys), "stuck-actuator")["verdict"] == "PASS"


def test_open_close_command_is_not_calibration_drift(tmp_path, capsys):
    def hand(i, a, s):
        closed = np.arange(len(a)) >= 180
        a[:, 5] = np.where(closed, 1.5, -1.5)
        s[:, 5] = np.where(closed, 1.4, 0.0) + np.random.default_rng(i).normal(0, 0.002, len(a))

    cal = _result(_check(_hdf5(tmp_path / "d", hand), capsys), "calibration-drift")
    assert cal["verdict"] == "PASS"
    assert cal["details"]["excluded_joints"]["5"] == "on/off command"


def test_capped_hdf5_audit_says_it_is_a_subset(tmp_path, capsys):
    source = _hdf5(tmp_path / "d")
    assert _check(source, capsys, "--max-episodes", "8")["truncated"] is True
    assert _check(source, capsys, "--max-episodes", "12")["truncated"] is False
    assert _check(source, capsys)["truncated"] is False


def test_check_subset_is_partial(tmp_path):
    source = _hdf5(tmp_path / "d")
    report, _ = run_checks(source, checks=["nan-and-normalization"])
    summary = summarize_report(report)
    assert summary["partial"] and summary["unchecked"] == ["checks-not-selected"]
    assert not summarize_report(run_checks(source)[0])["partial"]


@pytest.mark.parametrize("stop, partial", [(60, True), (198, False)])
def test_mcap_frames_without_a_command_are_reported(tmp_path, capsys, stop, partial):
    writer = pytest.importorskip("mcap.writer")
    src = tmp_path / "m"
    src.mkdir()
    for i in range(8):
        action = _traj(200, 4, i)
        with open(src / f"episode_{i}.mcap", "wb") as fh:
            w = writer.Writer(fh)
            w.start()
            schema = w.register_schema(name="sensor_msgs/msg/JointState", encoding="jsonschema", data=b"{}")
            chans = {t: w.register_channel(topic=t, message_encoding="json", schema_id=schema)
                     for t in ("/joint_states", "/joint_command")}
            for k in range(200):
                t = 1_000_000_000 + k * 20_000_000
                msg = json.dumps({"position": action[k].tolist()}).encode()
                w.add_message(channel_id=chans["/joint_states"], log_time=t, publish_time=t, data=msg)
                if k < stop:
                    w.add_message(channel_id=chans["/joint_command"], log_time=t, publish_time=t, data=msg)
            w.finish()
    report = _check(str(src), capsys)
    assert (report["frames_without_command"] > 0) is (stop == 60)
    assert report["partial"] is partial
