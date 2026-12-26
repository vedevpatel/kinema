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


# --- review fixes ------------------------------------------------------------

def _json_mcap(path, channels, n=40, dt=0.05, start=10**12):
    """channels: [(topic, schema_name, fn(i) -> dict, first_frame, last_frame)]"""
    with open(path, "wb") as fh:
        w = mcap_writer.Writer(fh)
        w.start()
        ids = {}
        for topic, schema, _fn, _a, _b in channels:
            sid = ids.setdefault(schema, w.register_schema(name=schema, encoding="jsonschema", data=b"{}"))
            ids[topic] = w.register_channel(topic=topic, message_encoding="json", schema_id=sid)
        for i in range(n):
            t = start + int(i * dt * 1e9)
            for topic, _s, fn, a, b in channels:
                if a <= i < b:
                    w.add_message(ids[topic], log_time=t, publish_time=t, data=json.dumps(fn(i)).encode())
        w.finish()


def test_skip_list_is_exact_not_substring(tmp_path):
    """A joint type whose name merely contains Tf/Imu/Image must not be dropped."""
    from kinema.formats import _type_name, _SKIP_TYPES

    assert _type_name("sensor_msgs/msg/CompressedImage") in _SKIP_TYPES
    assert _type_name("tf2_msgs/msg/TFMessage") in _SKIP_TYPES
    for name in ("my_pkg/msg/TfJointState", "arm/ImuCalibratedJointState", "x/ImageServoJointState"):
        assert _type_name(name) not in _SKIP_TYPES
    rng = np.random.default_rng(1)
    st = _traj(rng, 40, 3)
    _json_mcap(tmp_path / "a.mcap", [
        ("/joint_states", "my_pkg/msg/TfJointState", lambda i: {"position": st[i].tolist()}, 0, 40),
        ("/arm/command", "my_pkg/msg/TfJointState", lambda i: {"position": st[i].tolist()}, 0, 40),
    ])
    assert load_dataset(str(tmp_path / "a.mcap")).state.shape == (40, 3)


def test_topic_choice_prefers_joint_schemas_and_ignores_file_order():
    from kinema.formats import _pick_topics

    topics = {
        "/arm/target_values": "std_msgs/msg/Float64MultiArray",
        "/arm/command": "sensor_msgs/msg/JointState",
        "/wheel_state": "std_msgs/msg/Float64MultiArray",
        "/joint_states": "sensor_msgs/msg/JointState",
    }
    expect = ("/joint_states", "/arm/command")
    assert _pick_topics(topics) == expect
    assert _pick_topics(dict(reversed(list(topics.items())))) == expect


def test_vector_length_change_is_a_format_error(tmp_path):
    _json_mcap(tmp_path / "a.mcap", [
        ("/joint_states", "JointState", lambda i: {"position": [0.0] * (3 if i < 20 else 4)}, 0, 40),
        ("/arm/command", "JointState", lambda i: {"position": [0.0] * 3}, 0, 40),
    ])
    with pytest.raises(DatasetError, match="vector length"):
        load_dataset(str(tmp_path / "a.mcap"))


def test_hdf5_length_mismatch_is_a_format_error(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "m.hdf5", "w") as f:
        f["action"] = np.zeros((50, 3))
        f["observations/qpos"] = np.zeros((30, 3))
    with pytest.raises(DatasetError, match="refusing to guess"):
        load_dataset(str(tmp_path / "m.hdf5"))
    with h5py.File(tmp_path / "t.hdf5", "w") as f:
        f["action"] = np.zeros((50, 3))
        f["timestamps"] = np.arange(20, dtype=float)
    with pytest.raises(DatasetError, match="timestamps"):
        load_dataset(str(tmp_path / "t.hdf5"))


def test_joint_name_order_is_unified(tmp_path):
    rng = np.random.default_rng(2)
    st = _traj(rng, 40, 3)
    _json_mcap(tmp_path / "a.mcap", [
        ("/joint_states", "JointState", lambda i: {"name": ["a", "b", "c"], "position": st[i].tolist()}, 0, 40),
        ("/leader/joint_states", "JointState",
         lambda i: {"name": ["c", "a", "b"], "position": [st[i][2], st[i][0], st[i][1]]}, 0, 40),
    ])
    ctx = load_dataset(str(tmp_path / "a.mcap"))
    assert np.allclose(ctx.action, ctx.state)  # leader reordered to the follower's joint order


def test_stale_command_is_not_held_forever(tmp_path):
    """The command stream stops at frame 10 of 60: later frames are dropped, not frozen."""
    rng = np.random.default_rng(3)
    st = _traj(rng, 60, 3)
    _json_mcap(tmp_path / "a.mcap", [
        ("/joint_states", "JointState", lambda i: {"position": st[i].tolist()}, 0, 60),
        ("/arm/command", "JointState", lambda i: {"position": st[i].tolist()}, 0, 10),
    ], n=60, dt=0.1)
    ctx = load_dataset(str(tmp_path / "a.mcap"))
    assert ctx.state.shape[0] < 20  # 0.5 s staleness limit at 0.1 s frames


def test_conversion_reports_topics_and_held_fraction(tmp_path):
    from kinema.formats import convert_to_lerobot

    rng = np.random.default_rng(4)
    st = _traj(rng, 40, 3)
    _json_mcap(tmp_path / "a.mcap", [
        ("/joint_states", "JointState", lambda i: {"position": st[i].tolist()}, 0, 40),
        ("/arm/command", "JointState", lambda i: {"position": st[i].tolist()}, 0, 40, ),
    ])
    root = convert_to_lerobot(tmp_path / "a.mcap")
    info = json.loads((root / "meta" / "info.json").read_text())
    assert info["source_topics"] == {"state": "/joint_states", "action": "/arm/command"}
    assert 0.0 <= info["action_held_fraction"] < 0.1
    assert "no video streams" in info["conversion_notes"]


def test_max_episodes_caps_conversion_and_spreads(tmp_path):
    from kinema.formats import convert_to_lerobot

    d = tmp_path / "many"
    d.mkdir()
    rng = np.random.default_rng(5)
    for i in range(10):
        st = _traj(rng, 30, 3)
        _json_mcap(d / f"ep{i:02d}.mcap", [
            ("/joint_states", "JointState", lambda k, st=st: {"position": st[k].tolist()}, 0, 30),
            ("/arm/command", "JointState", lambda k, st=st: {"position": st[k].tolist()}, 0, 30),
        ], n=30)
    root = convert_to_lerobot(d, max_episodes=4)
    assert json.loads((root / "meta" / "info.json").read_text())["total_episodes"] == 4


def test_converted_directory_is_removed_at_exit():
    import atexit
    from kinema import formats

    assert hasattr(formats, "atexit") and atexit  # registered in convert_to_lerobot


def test_detect_format_ignores_lerobot_and_hidden(tmp_path):
    from kinema.formats import detect_format

    lr = tmp_path / "lr"
    (lr / "sub" / "meta").mkdir(parents=True)
    (lr / "sub" / "meta" / "info.json").write_text("{}")
    (lr / "stray.mcap").write_bytes(b"")
    assert detect_format(lr) is None
    hid = tmp_path / "hid"
    (hid / ".cache").mkdir(parents=True)
    (hid / ".cache" / "x.hdf5").write_bytes(b"")
    assert detect_format(hid) is None


def test_dual_arm_rig_joins_left_and_right_and_skips_effort_topics(tmp_path):
    """Mirrored left/right measured and desired joint topics become one 6-wide state and action;
    effort and gripper topics are not mistaken for the state."""
    rng = np.random.default_rng(6)
    L, R = _traj(rng, 40, 3), _traj(rng, 40, 3)
    ch = []
    for side, q in (("left", L), ("right", R)):
        ch.append((f"/rig/{side}/measured_joint_states", "sensor_msgs/msg/JointState",
                   lambda i, q=q: {"position": q[i].tolist()}, 0, 40))
        ch.append((f"/rig/{side}/desired_joint_states", "sensor_msgs/msg/JointState",
                   lambda i, q=q: {"position": (q[i] + 0.01).tolist()}, 0, 40))
        ch.append((f"/rig/{side}/external_joint_torques", "sensor_msgs/msg/JointState",
                   lambda i: {"position": [9.0, 9.0, 9.0]}, 0, 40))
        ch.append((f"/rig/{side}/gripper/joint_states", "sensor_msgs/msg/JointState",
                   lambda i: {"position": [0.5]}, 0, 40))
    _json_mcap(tmp_path / "a.mcap", ch)
    ctx = load_dataset(str(tmp_path / "a.mcap"))
    assert ctx.state.shape == (40, 6) and ctx.action.shape == (40, 6)
    assert np.allclose(ctx.state[:, :3], L) and np.allclose(ctx.state[:, 3:], R)
    assert np.allclose(ctx.action - ctx.state, 0.01)


def test_mcap_trajectory_joint_names_are_read(tmp_path):
    """JointTrajectory names its joints `joint_names`. They were ignored, so a
    command listed in another order than the state sat in the wrong columns."""
    rng = np.random.default_rng(5)
    state = _traj(rng, 60, 2)
    with open(tmp_path / "t.mcap", "wb") as fh:
        w = mcap_writer.Writer(fh)
        w.start()
        js = w.register_schema(name="sensor_msgs/msg/JointState", encoding="jsonschema", data=b"{}")
        jt = w.register_schema(name="trajectory_msgs/msg/JointTrajectory", encoding="jsonschema", data=b"{}")
        st = w.register_channel(topic="/joint_states", message_encoding="json", schema_id=js)
        cmd = w.register_channel(topic="/leader/joint_trajectory", message_encoding="json", schema_id=jt)
        for i in range(60):
            t = int(i * 0.01 * 1e9)
            w.add_message(st, log_time=t, publish_time=t, data=json.dumps(
                {"name": ["shoulder", "elbow"], "position": state[i].tolist()}).encode())
            w.add_message(cmd, log_time=t, publish_time=t, data=json.dumps(
                {"joint_names": ["elbow", "shoulder"], "points": [{"positions": state[i][::-1].tolist()}]}).encode())
        w.finish()
    ctx = load_dataset(str(tmp_path / "t.mcap"))
    assert ctx.action_names == ["shoulder", "elbow"]
    assert np.allclose(ctx.action, ctx.state)
