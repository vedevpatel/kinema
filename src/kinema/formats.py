"""HDF5 and MCAP readers.

Both formats are converted into a temporary LeRobot v3 layout (meta/info.json,
meta/stats.json, meta/tasks.parquet, meta/episodes, data/), so every existing
check runs on them unchanged. The conversion is read-only on the source.

Supported layouts
-----------------
HDF5 (needs `pip install kinema[hdf5]`):
  * robomimic / robosuite: /data/demo_N/{actions, obs/<key>}
  * ALOHA / ACT: one file per episode, /action and /observations/qpos
  * flat: /actions (or /action) plus /observations/state (or /states, /qpos)
  A directory of .hdf5 / .h5 files is read as one dataset (one file per
  episode when a file holds a single episode).

MCAP (needs `pip install kinema[mcap]`):
  * one .mcap file per episode (a directory of them is one dataset)
  * JSON, ROS 1, ROS 2 (CDR) or protobuf messages
  * state topic: first sensor_msgs/JointState-like topic (position field), or a
    topic whose name contains "state" / "joint"
  * action topic: a topic whose name contains "action", "command" or "cmd"
  Frame timeline = state message times; each action is the latest command at or
  before that time. Real timestamps are kept, so jitter shows up in
  timestamp-grid checks instead of being smoothed away.
"""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HDF5_SUFFIXES = (".hdf5", ".h5", ".hdf")
MCAP_SUFFIXES = (".mcap",)
DEFAULT_FPS = 20.0


class FormatError(Exception):
    """Unreadable or unsupported HDF5 / MCAP input."""


@dataclass
class RawEpisode:
    state: np.ndarray | None  # (T, ds) float
    action: np.ndarray  # (T, da) float
    timestamps: np.ndarray  # (T,) seconds from episode start
    name: str = ""
    state_names: list | None = None
    action_names: list | None = None


# --- detection -----------------------------------------------------------

def detect_format(path: Path) -> str | None:
    """'hdf5', 'mcap' or None. A directory counts when it holds such files
    and no LeRobot meta/info.json."""
    if path.is_file():
        s = path.suffix.lower()
        if s in HDF5_SUFFIXES:
            return "hdf5"
        if s in MCAP_SUFFIXES:
            return "mcap"
        return None
    if path.is_dir() and not (path / "meta" / "info.json").exists():
        files = [f for f in path.rglob("*") if f.is_file()]
        if any(f.suffix.lower() in MCAP_SUFFIXES for f in files):
            return "mcap"
        if any(f.suffix.lower() in HDF5_SUFFIXES for f in files):
            return "hdf5"
    return None


def _files(path: Path, suffixes: tuple[str, ...]) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(f for f in path.rglob("*") if f.is_file() and f.suffix.lower() in suffixes)


# --- HDF5 ----------------------------------------------------------------

_STATE_PREFERRED = ("robot0_joint_pos", "robot0_gripper_qpos")


def _import_h5py():
    try:
        import h5py
    except ImportError as e:
        raise FormatError("HDF5 support needs h5py: pip install 'kinema[hdf5]'") from e
    return h5py


def _lowdim_state(obs, h5py) -> np.ndarray | None:
    """Concatenate non-image float observations of one episode into (T, ds)."""
    keys = [k for k in _STATE_PREFERRED if k in obs]
    if not keys:
        keys = sorted(
            k for k, v in obs.items()
            if isinstance(v, h5py.Dataset) and v.ndim == 2 and v.dtype.kind == "f"
        )
    if not keys:
        return None
    parts = [np.asarray(obs[k], dtype=np.float64) for k in keys]
    n = min(len(p) for p in parts)
    return np.concatenate([p[:n] for p in parts], axis=1)


def _find(f, names):
    for n in names:
        if n in f:
            return f[n]
    return None


def _hdf5_episodes(path: Path) -> tuple[list[RawEpisode], float | None]:
    h5py = _import_h5py()
    episodes: list[RawEpisode] = []
    fps: float | None = None
    for fp in _files(path, HDF5_SUFFIXES):
        try:
            f = h5py.File(fp, "r")
        except OSError as e:
            raise FormatError(f"{fp}: not a readable HDF5 file ({e})") from e
        with f:
            for k in ("fps", "control_freq", "frequency"):
                if k in f.attrs:
                    fps = float(f.attrs[k])
            if "data" in f and any(k.startswith("demo") for k in f["data"]):
                demos = sorted(
                    (k for k in f["data"] if k.startswith("demo")),
                    key=lambda s: int(re.sub(r"\D", "", s) or 0),
                )
                for d in demos:
                    g = f["data"][d]
                    if "actions" not in g:
                        raise FormatError(f"{fp}:data/{d} has no 'actions' dataset")
                    action = np.asarray(g["actions"], dtype=np.float64)
                    state = _lowdim_state(g["obs"], h5py) if "obs" in g else None
                    if state is not None and len(state) != len(action):
                        n = min(len(state), len(action))
                        state, action = state[:n], action[:n]
                    episodes.append(RawEpisode(state, action, np.arange(len(action)) / (fps or DEFAULT_FPS), f"{fp.name}:{d}"))
                continue
            act = _find(f, ("action", "actions"))
            if act is None:
                raise FormatError(
                    f"{fp}: unsupported HDF5 layout (expected /data/demo_N/actions, or /action with /observations/qpos)"
                )
            action = np.asarray(act, dtype=np.float64)
            if action.ndim == 1:
                action = action[:, None]
            state = None
            st = _find(f, ("observations/qpos", "observations/state", "observations/joint_positions", "states", "qpos", "state"))
            if st is not None:
                state = np.asarray(st, dtype=np.float64)
                if state.ndim == 1:
                    state = state[:, None]
                n = min(len(state), len(action))
                state, action = state[:n], action[:n]
            ts = _find(f, ("timestamps", "timestamp", "time"))
            t = np.asarray(ts, dtype=np.float64)[: len(action)] if ts is not None else np.arange(len(action)) / (fps or DEFAULT_FPS)
            if len(t) == len(action):
                t = t - t[0]
            episodes.append(RawEpisode(state, action, t, fp.name))
    if not episodes:
        raise FormatError(f"no HDF5 episodes found under {path}")
    return episodes, fps


# --- MCAP ----------------------------------------------------------------

_ACTION_HINT = re.compile(r"action|command|cmd|leader|teleop|target|goal", re.I)
_SKIP_SCHEMA = re.compile(r"Image|PointCloud|LaserScan|CameraInfo|TFMessage|Tf|Odometry|Imu|Compressed|Video", re.I)
_STATE_HINT = re.compile(r"state|joint|qpos|position", re.I)


def _import_mcap():
    try:
        from mcap.reader import make_reader
    except ImportError as e:
        raise FormatError("MCAP support needs the mcap package: pip install 'kinema[mcap]'") from e
    return make_reader


def _vector(msg) -> np.ndarray | None:
    """Pull a numeric vector from a decoded message (ROS object or dict)."""
    def get(o, k):
        if isinstance(o, dict):
            return o.get(k)
        return getattr(o, k, None)

    for k in ("position", "positions", "data", "values", "qpos", "action", "command"):
        v = get(msg, k)
        if v is not None and not isinstance(v, (str, bytes)):
            try:
                a = np.asarray(list(v), dtype=np.float64)
            except (TypeError, ValueError):
                continue
            if a.ndim == 1 and a.size:
                return a
    pts = get(msg, "points")  # trajectory_msgs/JointTrajectory
    if pts:
        p0 = pts[0]
        return _vector(p0)
    return None


def _names(msg) -> list[str] | None:
    n = msg.get("name") if isinstance(msg, dict) else getattr(msg, "name", None)
    if n is None or isinstance(n, (str, bytes)):
        return None
    try:
        n = [str(x) for x in n]
    except TypeError:
        return None
    return n or None


def _decode_all(fp: Path):
    """Yield (topic, schema_name, log_time_ns, vector, joint_names) for every vector message."""
    make_reader = _import_mcap()
    # one decoder factory per message encoding family; each is optional
    factories = []
    for mod in ("mcap_ros2.decoder", "mcap_ros1.decoder", "mcap_protobuf.decoder"):
        try:
            factories.append(__import__(mod, fromlist=["DecoderFactory"]).DecoderFactory())
        except ImportError:
            continue
    decoders: dict[int, object] = {}
    try:
        with open(fp, "rb") as fh:
            reader = make_reader(fh)
            for schema, channel, message in reader.iter_messages():
                enc = channel.message_encoding
                if schema is not None and _SKIP_SCHEMA.search(schema.name):
                    continue  # bulky sensor streams: never decoded
                if enc == "json":
                    decoded = json.loads(message.data)
                else:
                    if channel.id not in decoders:
                        decoders[channel.id] = next(
                            (d for d in (f.decoder_for(enc, schema) for f in factories) if d is not None), None)
                        if decoders[channel.id] is None and not factories:
                            raise FormatError(f"{fp}: {enc} messages need an MCAP decoder: pip install 'kinema[mcap]'")
                    dec = decoders[channel.id]
                    if dec is None:
                        continue  # encoding this reader does not handle
                    decoded = dec(message.data)
                v = _vector(decoded)
                if v is not None:
                    yield channel.topic, (schema.name if schema else ""), message.log_time, v, _names(decoded)
    except FormatError:
        raise
    except Exception as e:  # noqa: BLE001 - corrupt file or undecodable message
        raise FormatError(f"{fp}: cannot read MCAP ({e})") from e


def _pick_topics(topics: dict[str, str]) -> tuple[str | None, str | None]:
    action = next((t for t in topics if _ACTION_HINT.search(t)), None)
    # the follower's own joint state is the state; a leader/teleop topic is the action
    plain = [t for t, s in topics.items() if t != action and "JointState" in s]
    state = next((t for t in plain if not _ACTION_HINT.search(t)), None) or (plain[0] if plain else None) \
        or next((t for t in topics if t != action and _STATE_HINT.search(t)), None)
    return state, action


def _mcap_episodes(path: Path) -> tuple[list[RawEpisode], float | None]:
    episodes: list[RawEpisode] = []
    for fp in _files(path, MCAP_SUFFIXES):
        series: dict[str, list[tuple[int, np.ndarray]]] = {}
        schemas: dict[str, str] = {}
        names: dict[str, list | None] = {}
        for topic, schema, t, v, nm in _decode_all(fp):
            series.setdefault(topic, []).append((t, v))
            schemas[topic] = schema
            if nm and len(nm) == len(v):
                names.setdefault(topic, nm)
        if not series:
            raise FormatError(f"{fp}: no numeric vector messages found (JSON, ROS 1, ROS 2 or protobuf topics expected)")
        st_topic, act_topic = _pick_topics(schemas)
        if act_topic is None:
            raise FormatError(f"{fp}: no action/command topic found (topics: {sorted(series)})")
        base = st_topic or act_topic
        base_t = np.array([t for t, _ in series[base]], dtype=np.int64)
        order = np.argsort(base_t, kind="stable")
        base_t = base_t[order]
        state = np.stack([series[base][i][1] for i in order]) if st_topic else None
        a_t = np.array([t for t, _ in series[act_topic]], dtype=np.int64)
        a_order = np.argsort(a_t, kind="stable")
        a_t = a_t[a_order]
        a_v = np.stack([series[act_topic][i][1] for i in a_order])
        # latest command at or before each frame; frames before the first command take it
        idx = np.clip(np.searchsorted(a_t, base_t, side="right") - 1, 0, len(a_t) - 1)
        action = a_v[idx]
        ts = (base_t - base_t[0]) / 1e9
        episodes.append(RawEpisode(state, action, ts, fp.name,
                                   names.get(st_topic) if st_topic else None, names.get(act_topic)))
    if not episodes:
        raise FormatError(f"no MCAP files found under {path}")
    return episodes, None


# --- LeRobot v3 writer ---------------------------------------------------

def _stats(a: np.ndarray) -> dict:
    a = a[np.isfinite(a).all(axis=1)]
    if not len(a):
        a = np.zeros((1, a.shape[1] if a.ndim == 2 else 1))
    return {
        "mean": a.mean(axis=0).tolist(),
        "std": a.std(axis=0).tolist(),
        "min": a.min(axis=0).tolist(),
        "max": a.max(axis=0).tolist(),
        "count": [len(a)],
    }


def write_lerobot(episodes: list[RawEpisode], root: Path, fps: float, source_format: str,
                  fps_assumed: bool = False) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    da = episodes[0].action.shape[1]
    has_state = all(e.state is not None for e in episodes)
    ds = episodes[0].state.shape[1] if has_state else 0
    for e in episodes:
        if e.action.shape[1] != da or (has_state and e.state.shape[1] != ds):
            raise FormatError(f"{e.name}: dimensions differ from the first episode (action {e.action.shape[1]} vs {da})")
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    ep_col, fi_col, ts_col, ti_col = [], [], [], []
    st_rows, ac_rows = [], []
    for i, e in enumerate(episodes):
        n = len(e.action)
        ep_col += [i] * n
        fi_col += list(range(n))
        ts_col += [float(x) for x in e.timestamps[:n]]
        ti_col += [0] * n
        ac_rows.append(e.action)
        if has_state:
            st_rows.append(e.state)
    action_all = np.concatenate(ac_rows)
    cols = {
        "episode_index": pa.array(ep_col, type=pa.int64()),
        "frame_index": pa.array(fi_col, type=pa.int64()),
        "timestamp": pa.array(ts_col, type=pa.float64()),
        "task_index": pa.array(ti_col, type=pa.int64()),
        "action": pa.array(action_all.tolist(), type=pa.list_(pa.float64())),
    }
    state_all = None
    if has_state:
        state_all = np.concatenate(st_rows)
        cols["observation.state"] = pa.array(state_all.tolist(), type=pa.list_(pa.float64()))
    pq.write_table(pa.table(cols), root / "data" / "chunk-000" / "file-000.parquet")

    ep_arr = np.asarray(ep_col)
    feats = [("action", action_all)] + ([("observation.state", state_all)] if has_state else [])
    stat_cols: dict[str, list] = {}
    for i in range(len(episodes)):
        sel = ep_arr == i
        for feat, arr in feats:
            for k, v in _stats(arr[sel]).items():
                stat_cols.setdefault(f"stats/{feat}/{k}", []).append(v)
    pq.write_table(
        pa.table({
            "episode_index": pa.array(range(len(episodes)), type=pa.int64()),
            "length": pa.array([len(e.action) for e in episodes], type=pa.int64()),
            "tasks": pa.array([["unlabeled"] for _ in episodes], type=pa.list_(pa.string())),
            "data/chunk_index": pa.array([0] * len(episodes), type=pa.int64()),
            "data/file_index": pa.array([0] * len(episodes), type=pa.int64()),
            **{c: pa.array(v, type=pa.list_(pa.int64() if c.endswith("/count") else pa.float64()))
               for c, v in stat_cols.items()},
        }),
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(pa.table({"task_index": pa.array([0], type=pa.int64()), "task": pa.array(["unlabeled"])}),
                   root / "meta" / "tasks.parquet")
    (root / "meta" / "stats.json").write_text(json.dumps({f: _stats(a) for f, a in feats}))
    features = {
        "action": {"dtype": "float64", "shape": [da], "names": episodes[0].action_names or [f"action_{j}" for j in range(da)]},
        "timestamp": {"dtype": "float64", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
    }
    if has_state:
        features["observation.state"] = {"dtype": "float64", "shape": [ds], "names": episodes[0].state_names or [f"state_{j}" for j in range(ds)]}
    (root / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0",
        "fps": fps,
        "total_episodes": len(episodes),
        "total_frames": int(len(ep_col)),
        "features": features,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "converted_from": source_format,
        "fps_assumed": fps_assumed,
    }, indent=2))
    return root


def _estimate_fps(episodes: list[RawEpisode]) -> float | None:
    dts = np.concatenate([np.diff(e.timestamps) for e in episodes if len(e.timestamps) > 1] or [np.array([])])
    dts = dts[dts > 0]
    return float(round(1.0 / np.median(dts), 3)) if len(dts) else None


def convert_to_lerobot(path: Path, fmt: str | None = None, workdir: Path | None = None) -> Path:
    """Convert an HDF5 / MCAP source into a temporary LeRobot v3 directory."""
    fmt = fmt or detect_format(path)
    if fmt == "hdf5":
        episodes, fps = _hdf5_episodes(path)
    elif fmt == "mcap":
        episodes, fps = _mcap_episodes(path)
    else:
        raise FormatError(f"{path}: not an HDF5 or MCAP source")
    assumed = False
    if fps is None:
        fps = _estimate_fps(episodes) if fmt == "mcap" else None
    if fps is None:
        fps, assumed = DEFAULT_FPS, True
    root = workdir or Path(tempfile.mkdtemp(prefix=f"kinema-{fmt}-"))
    return write_lerobot(episodes, root, fps, fmt, fps_assumed=assumed)
