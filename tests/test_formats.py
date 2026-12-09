"""HDF5 and MCAP readers: conversion to the LeRobot layout and a full audit run."""

from __future__ import annotations

import json

import numpy as np
import pytest

from kinema.checks import ALL_CHECKS, CheckConfig
from kinema.dataset import DatasetError, load_dataset
from kinema.formats import detect_format


def _traj(rng, n, dim=6):
    t = np.linspace(0, 4 * np.pi, n)
    return np.stack([np.sin(t + rng.uniform(0, 6.28)) + 0.05 * rng.standard_normal(n) for _ in range(dim)], axis=1)


def _audit(ctx):
    out = {}
    for c in ALL_CHECKS:
        r = c.run(ctx, CheckConfig())
        out[r.check_id] = r
    return out


# --- HDF5 ------------------------------------------------------------------

h5py = pytest.importorskip("h5py")


def _robomimic(path, n_demo=8, n=80, drift=False):
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f.attrs["fps"] = 20
        for d in range(n_demo):
            g = f.create_group(f"data/demo_{d}")
            state = _traj(rng, n)
            action = state + 0.005 * rng.standard_normal(state.shape)
            if drift:
                action[:, 2] += 0.35 * (state.max() - state.min())
            g.create_dataset("actions", data=action)
            obs = g.create_group("obs")
            obs.create_dataset("robot0_joint_pos", data=state[:, :5])
            obs.create_dataset("robot0_gripper_qpos", data=state[:, 5:])
            obs.create_dataset("agentview_image", data=np.zeros((n, 4, 4, 3), dtype=np.uint8))


def test_robomimic_converts_and_audits(tmp_path):
    p = tmp_path / "demo.hdf5"
    _robomimic(p)
    assert detect_format(p) == "hdf5"
    ctx = load_dataset(str(p))
    assert ctx.total_episodes == 8
    assert ctx.fps == 20.0
    assert ctx.state.shape[1] == 6 and ctx.action.shape[1] == 6  # images skipped
    res = _audit(ctx)
    assert not [k for k, r in res.items() if "crashed" in r.skip_reason]


def test_robomimic_planted_calibration_drift_is_caught(tmp_path):
    clean, bad = tmp_path / "clean.hdf5", tmp_path / "bad.hdf5"
    _robomimic(clean)
    _robomimic(bad, drift=True)
    c, b = _audit(load_dataset(str(clean))), _audit(load_dataset(str(bad)))
    cal = [k for k in b if "calibration" in k]
    assert cal, "calibration check missing"
    assert str(b[cal[0]].verdict) != str(c[cal[0]].verdict) or len(b[cal[0]].findings) > len(c[cal[0]].findings)


def test_aloha_one_file_per_episode(tmp_path):
    rng = np.random.default_rng(1)
    for i in range(5):
        with h5py.File(tmp_path / f"episode_{i}.hdf5", "w") as f:
            s = _traj(rng, 60, 14)
            f.create_dataset("action", data=s)
            f.create_dataset("observations/qpos", data=s + 0.01)
    assert detect_format(tmp_path) == "hdf5"
    ctx = load_dataset(str(tmp_path))
    assert ctx.total_episodes == 5 and ctx.state.shape[1] == 14
    info = json.loads((ctx.root / "meta" / "info.json").read_text())
    assert info["fps_assumed"] is True  # no fps in the files: flagged, not silent


def test_hdf5_unsupported_layout_is_a_clean_error(tmp_path):
    with h5py.File(tmp_path / "x.hdf5", "w") as f:
        f.create_dataset("something", data=np.zeros(3))
    with pytest.raises(DatasetError, match="unsupported HDF5 layout"):
        load_dataset(str(tmp_path / "x.hdf5"))


def test_corrupt_hdf5_is_a_clean_error(tmp_path):
    (tmp_path / "bad.hdf5").write_bytes(b"not hdf5")
    with pytest.raises(DatasetError):
        load_dataset(str(tmp_path / "bad.hdf5"))


# --- MCAP ------------------------------------------------------------------

mcap_writer = pytest.importorskip("mcap.writer")


def _mcap_json(path, n=100, hz=20, jitter=0.0):
    rng = np.random.default_rng(2)
    state = _traj(rng, n)
    with open(path, "wb") as fh:
        w = mcap_writer.Writer(fh)
        w.start()
        schema = w.register_schema(name="JointState", encoding="jsonschema", data=b'{"type":"object"}')
        st = w.register_channel(topic="/joint_states", message_encoding="json", schema_id=schema)
        ac = w.register_channel(topic="/arm/command", message_encoding="json", schema_id=schema)
        for i in range(n):
            t = int((i / hz + jitter * rng.uniform(-1, 1) / hz) * 1e9) + 10**12
            w.add_message(st, log_time=t, publish_time=t, data=json.dumps({"position": state[i].tolist()}).encode())
            w.add_message(ac, log_time=t, publish_time=t, data=json.dumps({"position": (state[i] + 0.01).tolist()}).encode())
        w.finish()


def test_mcap_json_converts_and_audits(tmp_path):
    for i in range(4):
        _mcap_json(tmp_path / f"ep{i}.mcap")
    assert detect_format(tmp_path) == "mcap"
    ctx = load_dataset(str(tmp_path))
    assert ctx.total_episodes == 4
    assert ctx.fps == pytest.approx(20.0, abs=0.5)  # estimated from message times
    assert ctx.state.shape[1] == 6
    res = _audit(ctx)
    assert not [k for k, r in res.items() if "crashed" in r.skip_reason]


def test_mcap_without_action_topic_is_a_clean_error(tmp_path):
    with open(tmp_path / "a.mcap", "wb") as fh:
        w = mcap_writer.Writer(fh)
        w.start()
        s = w.register_schema(name="X", encoding="jsonschema", data=b"{}")
        c = w.register_channel(topic="/joint_states", message_encoding="json", schema_id=s)
        w.add_message(c, log_time=1, publish_time=1, data=b'{"position":[1,2]}')
        w.finish()
    with pytest.raises(DatasetError, match="no action/command topic"):
        load_dataset(str(tmp_path / "a.mcap"))


def test_mcap_ros2_joint_state(tmp_path):
    ros2w = pytest.importorskip("mcap_ros2.writer")
    path = tmp_path / "r.mcap"
    rng = np.random.default_rng(3)
    state = _traj(rng, 50, 3)
    msg_def = "string[] name\nfloat64[] position\n"
    with open(path, "wb") as fh:
        w = ros2w.Writer(fh)
        sch = w.register_msgdef("sensor_msgs/msg/JointState", msg_def)
        for i in range(50):
            t = int(i * 0.05 * 1e9) + 10**12
            for topic in ("/joint_states", "/arm/command"):
                w.write_message(topic, sch, {"name": ["a", "b", "c"], "position": state[i].tolist()}, log_time=t, publish_time=t)
        w.finish()
    ctx = load_dataset(str(path))
    assert ctx.total_episodes == 1 and ctx.state.shape == (50, 3)


def test_mcap_leader_follower_topics_and_names(tmp_path):
    """Teleop rigs publish the follower on /joint_states and the leader arm on
    /leader/joint_states: the leader is the action. Bulky image topics are skipped."""
    rng = np.random.default_rng(4)
    state = _traj(rng, 60, 4)
    with open(tmp_path / "t.mcap", "wb") as fh:
        w = mcap_writer.Writer(fh)
        w.start()
        js = w.register_schema(name="sensor_msgs/msg/JointState", encoding="jsonschema", data=b"{}")
        im = w.register_schema(name="sensor_msgs/msg/CompressedImage", encoding="jsonschema", data=b"{}")
        f = w.register_channel(topic="/joint_states", message_encoding="json", schema_id=js)
        lead = w.register_channel(topic="/leader/joint_states", message_encoding="json", schema_id=js)
        cam = w.register_channel(topic="/camera/image/compressed", message_encoding="json", schema_id=im)
        for i in range(60):
            t = int(i * 0.01 * 1e9)
            names = ["j1", "j2", "j3", "j4"]
            w.add_message(f, log_time=t, publish_time=t, data=json.dumps({"name": names, "position": state[i].tolist()}).encode())
            w.add_message(lead, log_time=t, publish_time=t, data=json.dumps({"name": names, "position": (state[i] + 0.02).tolist()}).encode())
            w.add_message(cam, log_time=t, publish_time=t, data=json.dumps({"data": [1, 2, 3]}).encode())
        w.finish()
    ctx = load_dataset(str(tmp_path / "t.mcap"))
    assert ctx.state.shape == (60, 4) and ctx.action.shape == (60, 4)
    assert np.allclose(ctx.action - ctx.state, 0.02)
    assert ctx.state_names == ["j1", "j2", "j3", "j4"]


def test_mcp_run_checks_reads_hdf5_and_mcap(tmp_path):
    """The MCP copilot takes the same sources as the CLI."""
    from test_mcp_protocol import Session, _text

    h5 = tmp_path / "demo.hdf5"
    _robomimic(h5)
    mc = tmp_path / "mc"
    mc.mkdir()
    for i in range(3):
        _mcap_json(mc / f"ep{i}.mcap")
    s = Session()
    for n, src in enumerate((h5, mc)):
        reply = s.call(n, "run_checks", {"dataset": str(src), "report_path": str(tmp_path / f"r{n}.json")})
        assert not reply["result"].get("isError"), _text(reply)
        assert json.loads(_text(reply))["episodes"] in (8, 3)


def test_mcap_ros1_joint_state(tmp_path):
    ros1w = pytest.importorskip("mcap_ros1.writer")
    path = tmp_path / "r1.mcap"
    rng = np.random.default_rng(4)
    state = _traj(rng, 40, 3)
    with open(path, "wb") as fh:
        w = ros1w.Writer(fh)
        for i in range(40):
            t = int(i * 0.05 * 1e9) + 10**12
            for topic in ("/joint_states", "/arm/command"):
                w.write_message(topic, _Ros1JointState(["a", "b", "c"], state[i].tolist()), log_time=t, publish_time=t)
        w.finish()
    ctx = load_dataset(str(path))
    assert ctx.total_episodes == 1 and ctx.state.shape == (40, 3)


class _Ros1JointState:
    _type = "sensor_msgs/JointState"
    _full_text = "string[] name\nfloat64[] position\n"
    _md5sum = "00000000000000000000000000000000"

    def __init__(self, name, position):
        self.name, self.position = name, position

    def serialize(self, buff):
        import struct
        buff.write(struct.pack("<I", len(self.name)))
        for n in self.name:
            b = n.encode()
            buff.write(struct.pack("<I", len(b)) + b)
        buff.write(struct.pack("<I", len(self.position)))
        buff.write(struct.pack(f"<{len(self.position)}d", *self.position))


def test_mcap_protobuf_joint_state(tmp_path):
    pbw = pytest.importorskip("mcap_protobuf.writer")
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    fd = descriptor_pb2.FileDescriptorProto(name="js.proto", package="robot", syntax="proto3")
    m = fd.message_type.add(name="JointState")
    m.field.add(name="name", number=1, type=9, label=3)
    m.field.add(name="position", number=2, type=1, label=3)
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fd)
    cls = message_factory.GetMessageClass(pool.FindMessageTypeByName("robot.JointState"))
    path = tmp_path / "pb.mcap"
    rng = np.random.default_rng(5)
    state = _traj(rng, 40, 3)
    with open(path, "wb") as fh:
        w = pbw.Writer(fh)
        for i in range(40):
            t = int(i * 0.05 * 1e9) + 10**12
            for topic in ("/joint_states", "/arm/command"):
                w.write_message(topic, cls(name=["a", "b", "c"], position=state[i].tolist()), log_time=t, publish_time=t)
        w.finish()
    ctx = load_dataset(str(path))
    assert ctx.total_episodes == 1 and ctx.state.shape == (40, 3)
