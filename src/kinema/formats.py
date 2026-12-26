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

import atexit
import json
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

HDF5_SUFFIXES = (".hdf5", ".h5", ".hdf")
MCAP_SUFFIXES = (".mcap",)
DEFAULT_FPS = 20.0
MAX_ACTION_AGE_FLOOR_S = 0.5  # a held command older than this is not trusted
MAX_ACTION_AGE_PERIODS = 5  # ... or 5 command periods, whichever is longer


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
    held_fraction: float | None = None  # share of frames that reuse an earlier command
    topics: tuple | None = None  # (state_topic, action_topic) for MCAP sources
    dropped_frames: int = 0  # MCAP frames left out for lack of a fresh command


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
    if path.is_dir() and not any(path.rglob("meta/info.json")):
        files = [f for f in path.rglob("*") if f.is_file() and not _hidden(f, path)]
        n_mcap = sum(f.suffix.lower() in MCAP_SUFFIXES for f in files)
        n_h5 = sum(f.suffix.lower() in HDF5_SUFFIXES for f in files)
        if n_mcap or n_h5:
            return "mcap" if n_mcap >= n_h5 else "hdf5"
    return None


def _hidden(f: Path, root: Path) -> bool:
    return any(part.startswith(".") for part in f.relative_to(root).parts)


def _spread(items: list, n: int | None) -> list:
    """At most n items, evenly spread over the sorted list (deterministic)."""
    if n is None or len(items) <= n:
        return items
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in sorted(set(idx.tolist()))]


def _files(path: Path, suffixes: tuple[str, ...]) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(f for f in path.rglob("*")
                  if f.is_file() and f.suffix.lower() in suffixes and not _hidden(f, path))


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


def _align(state: np.ndarray | None, action: np.ndarray, where: str) -> tuple[np.ndarray | None, np.ndarray]:
    """Trim a one-frame offset (obs often holds T+1 rows); anything larger is an error."""
    if state is None:
        return None, action
    if abs(len(state) - len(action)) > 1:
        raise FormatError(f"{where}: {len(state)} state rows vs {len(action)} actions; refusing to guess the alignment")
    n = min(len(state), len(action))
    return state[:n], action[:n]


def _as2d(a: np.ndarray) -> np.ndarray:
    return a[:, None] if a.ndim == 1 else a.reshape(len(a), -1)


def _hdf5_episodes(path: Path, max_episodes: int | None = None) -> tuple[list[RawEpisode], float | None]:
    h5py = _import_h5py()
    episodes: list[RawEpisode] = []
    fps_seen: list[float] = []
    files = _spread(_files(path, HDF5_SUFFIXES), max_episodes)
    per_file = None if max_episodes is None else max(1, -(-max_episodes // len(files)))
    for fp in files:
        try:
            f = h5py.File(fp, "r")
        except OSError as e:
            raise FormatError(f"{fp}: not a readable HDF5 file ({e})") from e
        try:
            with f:
                fps_file = None
                for k in ("fps", "control_freq", "frequency"):
                    if k in f.attrs:
                        fps_file = float(f.attrs[k])
                if fps_file:
                    fps_seen.append(fps_file)
                step = fps_file or DEFAULT_FPS
                if "data" in f and any(k.startswith("demo") for k in f["data"]):
                    demos = sorted(
                        (k for k in f["data"] if k.startswith("demo")),
                        key=lambda s: int(re.sub(r"\D", "", s) or 0),
                    )
                    for d in _spread(demos, per_file):
                        g = f["data"][d]
                        if "actions" not in g:
                            raise FormatError(f"{fp}:data/{d} has no 'actions' dataset")
                        action = _as2d(np.asarray(g["actions"], dtype=np.float64))
                        state = _lowdim_state(g["obs"], h5py) if "obs" in g else None
                        state, action = _align(state, action, f"{fp.name}:{d}")
                        episodes.append(RawEpisode(state, action, np.arange(len(action)) / step, f"{fp.name}:{d}"))
                    continue
                act = _find(f, ("action", "actions"))
                if act is None:
                    raise FormatError(
                        f"{fp}: unsupported HDF5 layout (expected /data/demo_N/actions, or /action with /observations/qpos)"
                    )
                action = _as2d(np.asarray(act, dtype=np.float64))
                state = None
                st = _find(f, ("observations/qpos", "observations/state", "observations/joint_positions", "states", "qpos", "state"))
                if st is not None:
                    state = _as2d(np.asarray(st, dtype=np.float64))
                state, action = _align(state, action, fp.name)
                ts = _find(f, ("timestamps", "timestamp", "time"))
                t = None
                if ts is not None:
                    t = np.asarray(ts, dtype=np.float64).reshape(-1)[: len(action)]
                    if len(t) != len(action):
                        raise FormatError(f"{fp.name}: {len(t)} timestamps for {len(action)} frames")
                    t = t - t[0]
                if t is None:
                    t = np.arange(len(action)) / step
                episodes.append(RawEpisode(state, action, t, fp.name))
        except FormatError:
            raise
        except (ValueError, KeyError, TypeError, OSError) as e:
            raise FormatError(f"{fp}: cannot read HDF5 layout ({e})") from e
    if not episodes:
        raise FormatError(f"no HDF5 episodes found under {path}")
    if len(set(fps_seen)) > 1:
        print(f"kinema: HDF5 files report different frame rates {sorted(set(fps_seen))}; using {fps_seen[0]}", file=sys.stderr)
    return _spread(episodes, max_episodes), (fps_seen[0] if fps_seen else None)


# --- MCAP ----------------------------------------------------------------

_ACTION_HINT = re.compile(r"action|command|cmd|leader|teleop|target|goal|desired", re.I)
# effort, wrench, pose and similar topics are never the joint state or action
_NOT_JOINT = re.compile(r"torque|effort|wrench|twist|pose|transition|diagnostic|gripper", re.I)
_SIDE = re.compile(r"(?<![A-Za-z])(left|right)(?![A-Za-z])")
# Bulky or non-joint message types, matched exactly on the last path segment of
# the schema name (sensor_msgs/msg/Image, foxglove.RawImage, ...). Never decoded.
_SKIP_TYPES = frozenset({
    "Image", "CompressedImage", "RawImage", "CompressedVideo", "CameraInfo", "CameraCalibration",
    "PointCloud", "PointCloud2", "LaserScan", "TFMessage", "FrameTransforms", "FrameTransform",
    "Odometry", "Imu", "MagneticField", "NavSatFix", "LocationFix",
})
_PREFERRED_TYPES = ("JointState", "JointTrajectory", "JointTrajectoryControllerState", "JointJog")
_ARRAY_TYPES = ("Float64MultiArray", "Float32MultiArray", "Int32MultiArray")


def _type_name(schema_name: str) -> str:
    return re.split(r"[/.]", schema_name or "")[-1]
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
    def get(k):
        return msg.get(k) if isinstance(msg, dict) else getattr(msg, k, None)

    # JointState says `name`; JointTrajectory (the usual command) `joint_names`
    n = get("name")
    if n is None or isinstance(n, str) and not n:
        n = get("joint_names")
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
    decoders: dict[int, Any] = {}
    try:
        with open(fp, "rb") as fh:
            reader = make_reader(fh)
            for schema, channel, message in reader.iter_messages():
                enc = channel.message_encoding
                if schema is not None and _type_name(schema.name) in _SKIP_TYPES:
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


def _rank(schema: str) -> int:
    t = _type_name(schema)
    if t in _PREFERRED_TYPES:
        return 2
    if t in _ARRAY_TYPES:
        return 1
    return 0


def _side_group(cands: list[str]) -> list[str]:
    """Topics that differ only in a left/right path segment form one multi-arm
    group, ordered left then right. Otherwise the first candidate alone."""
    groups: dict[str, list[str]] = {}
    for t in cands:
        groups.setdefault(_SIDE.sub("{side}", t), []).append(t)
    if not groups:
        return []
    key = max(groups, key=lambda k: (len(groups[k]), k == cands[0] or cands[0] in groups[k]))
    members = groups[key]
    if len(members) == 1:
        return [cands[0]]
    return sorted(members, key=lambda t: (0 if re.search(r"(?<![A-Za-z])left(?![A-Za-z])", t) else 1, t))


def _pick_groups(topics: dict[str, str]) -> tuple[list[str], list[str]]:
    """State and action topic lists. Joint-type schemas win over generic ones;
    ties break on topic name so the choice never depends on file order. A rig
    that publishes left and right arms on mirrored topics yields both, in order."""
    ordered = sorted(topics, key=lambda t: (-_rank(topics[t]), t))
    usable = [t for t in ordered if not _NOT_JOINT.search(t)]
    action_c = [t for t in usable if _ACTION_HINT.search(t)]
    rest = [t for t in usable if t not in action_c]
    state_c = ([t for t in rest if _type_name(topics[t]) in _PREFERRED_TYPES]
               or [t for t in rest if _STATE_HINT.search(t)])
    return (_side_group(state_c) if state_c else []), (_side_group(action_c) if action_c else [])


def _pick_topics(topics: dict[str, str]) -> tuple[str | None, str | None]:
    st, ac = _pick_groups(topics)
    return (st[0] if st else None), (ac[0] if ac else None)


def _stack(rows: list[np.ndarray], topic: str, fp: Path) -> np.ndarray:
    widths = {len(v) for v in rows}
    if len(widths) != 1:
        raise FormatError(f"{fp}: topic {topic} changes vector length mid-recording ({sorted(widths)})")
    return np.stack(rows)


def _hold_action(base_t: np.ndarray, a_t: np.ndarray, a_v: np.ndarray):
    """Latest command at or before each frame, within a staleness limit.

    Frames before the first command or whose newest command is older than
    max(0.5 s, 5 command periods) are dropped, so a stalled command stream
    cannot pose as a stuck actuator. Returns (keep_mask, action, held_fraction)."""
    idx = np.searchsorted(a_t, base_t, side="right") - 1
    dts = np.diff(a_t) / 1e9
    dts = dts[dts > 0]
    max_age = max(MAX_ACTION_AGE_FLOOR_S, MAX_ACTION_AGE_PERIODS * float(np.median(dts))) if len(dts) else MAX_ACTION_AGE_FLOOR_S
    age = np.where(idx >= 0, (base_t - a_t[np.clip(idx, 0, None)]) / 1e9, np.inf)
    keep = (idx >= 0) & (age <= max_age)
    idx_k = idx[keep]
    held = float(np.mean(idx_k[1:] == idx_k[:-1])) if len(idx_k) > 1 else 0.0
    return keep, a_v[np.clip(idx, 0, None)][keep], held


def _mcap_episodes(path: Path, max_episodes: int | None = None) -> tuple[list[RawEpisode], float | None]:
    episodes: list[RawEpisode] = []
    for fp in _spread(_files(path, MCAP_SUFFIXES), max_episodes):
        series: dict[str, list[tuple[int, np.ndarray]]] = {}
        schemas: dict[str, str] = {}
        names: dict[str, list | None] = {}
        for topic, schema, t, v, nm in _decode_all(fp):
            if nm and len(nm) == len(v):
                first = names.setdefault(topic, nm) or nm
                if nm != first:
                    if sorted(nm) != sorted(first):
                        raise FormatError(f"{fp}: joint names on {topic} change mid-recording")
                    v = v[[nm.index(n) for n in first]]  # same joints, different order: restore the first order
            series.setdefault(topic, []).append((t, v))
            schemas[topic] = schema
        if not series:
            raise FormatError(f"{fp}: no numeric vector messages found (JSON, ROS 1, ROS 2 or protobuf topics expected)")
        st_topics, act_topics = _pick_groups(schemas)
        if not act_topics:
            raise FormatError(f"{fp}: no action/command topic found (topics: {sorted(series)})")
        act_topic = act_topics[0]
        base_group = st_topics or act_topics
        base = base_group[0]
        base_t = np.array([t for t, _ in series[base]], dtype=np.int64)
        order = np.argsort(base_t, kind="stable")
        base_t = base_t[order]

        def _member(topic: str) -> tuple[np.ndarray, np.ndarray]:
            tt = np.array([t for t, _ in series[topic]], dtype=np.int64)
            o = np.argsort(tt, kind="stable")
            return tt[o], _stack([series[topic][i][1] for i in o], topic, fp)

        keep = np.ones(len(base_t), dtype=bool)
        state = None
        if st_topics:
            cols = []
            for tp in st_topics:
                if tp == base:
                    cols.append(_stack([series[base][i][1] for i in order], base, fp))
                else:
                    tt, vv = _member(tp)
                    k, v_, _h = _hold_action(base_t, tt, vv)
                    keep &= k
                    cols.append(np.zeros((len(base_t), vv.shape[1])) if not k.any() else
                                vv[np.clip(np.searchsorted(tt, base_t, side="right") - 1, 0, None)])
            state = np.concatenate(cols, axis=1)
        act_cols, helds = [], []
        for tp in act_topics:
            tt, vv = _member(tp)
            k, _v, h = _hold_action(base_t, tt, vv)
            keep &= k
            act_cols.append(vv[np.clip(np.searchsorted(tt, base_t, side="right") - 1, 0, None)])
            helds.append(h)
        held = float(np.mean(helds))
        if not keep.any():
            raise FormatError(f"{fp}: no frame has a fresh {act_topic} command (stale or out of time range)")
        action = np.concatenate(act_cols, axis=1)[keep]
        if state is not None:
            state = state[keep]
        ts = (base_t[keep] - base_t[keep][0]) / 1e9

        def _joined(group: list[str]) -> list | None:
            if len(group) == 1:
                return names.get(group[0])
            parts = [names.get(g) for g in group]
            if any(pn is None for pn in parts):
                return None
            flat = [n for pn in parts for n in (pn or [])]
            if len(set(flat)) == len(flat):  # left/right arms already named apart
                return flat
            return [f"{g.strip('/').replace('/', '.')}:{n}" for g, pn in zip(group, parts) for n in (pn or [])]

        st_names = _joined(st_topics) if st_topics else None
        act_names = _joined(act_topics)
        if len(st_topics) == 1 and len(act_topics) == 1 and st_names and act_names \
                and st_names != act_names and sorted(st_names) == sorted(act_names):
            action = action[:, [act_names.index(n) for n in st_names]]  # one joint order for state and action
            act_names = st_names
        ignored = sorted(t for t in schemas if t not in st_topics and t not in act_topics)
        print(f"kinema: {fp.name}: state={'+'.join(st_topics) or '-'} action={'+'.join(act_topics)} "
              f"frames={int(keep.sum())}/{len(keep)} held-command={held:.0%}"
              + (f" ignored-vector-topics={len(ignored)}" if ignored else ""), file=sys.stderr)
        episodes.append(RawEpisode(state, action, ts, fp.name, st_names, act_names, held))
        episodes[-1].topics = ('+'.join(st_topics) or None, '+'.join(act_topics))
        episodes[-1].dropped_frames = int(len(keep) - keep.sum())
    if not episodes:
        raise FormatError(f"no MCAP files found under {path}")
    _align_joint_order(episodes)
    return episodes, None


def _align_joint_order(episodes: list[RawEpisode]) -> None:
    """Put every file's named joints in the order the first named file uses,
    so a column means the same joint in every episode. Files whose names are
    not the same set cannot be lined up and are refused."""
    for vector in ("state", "action"):
        ref: list | None = None
        ref_file = ""
        for ep in episodes:
            values, names = getattr(ep, vector), getattr(ep, f"{vector}_names")
            if values is None or not names:
                continue
            if ref is None:
                ref, ref_file = names, ep.name
            elif names != ref:
                if sorted(names) != sorted(ref) or len(set(ref)) != len(ref):
                    raise FormatError(f"{ep.name}: {vector} joint names differ from those in "
                                      f"{ref_file}, so their columns cannot be lined up")
                setattr(ep, vector, values[:, [names.index(n) for n in ref]])
                setattr(ep, f"{vector}_names", list(ref))


def _has_more_episodes(path: Path, fmt: str, limit: int) -> bool:
    """Whether a capped read leaves episodes of the source out."""
    if fmt == "mcap":
        return len(_files(path, MCAP_SUFFIXES)) > limit
    h5py = _import_h5py()
    total = 0
    for fp in _files(path, HDF5_SUFFIXES):
        try:
            with h5py.File(fp, "r") as f:
                demos = [k for k in f["data"] if k.startswith("demo")] if "data" in f else []
        except (OSError, TypeError, ValueError):
            demos = []  # unreadable files are reported by the reader itself
        total += len(demos) or 1
        if total > limit:
            return True
    return False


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
                  fps_assumed: bool = False, extra: dict | None = None) -> Path:
    extra = extra or {}
    import pyarrow as pa
    import pyarrow.parquet as pq

    da = episodes[0].action.shape[1]
    has_state = all(e.state is not None for e in episodes)
    states = [e.state for e in episodes if e.state is not None] if has_state else []
    ds = states[0].shape[1] if states else 0
    for e in episodes:
        if e.action.shape[1] != da or (e.state is not None and e.state.shape[1] != ds):
            raise FormatError(f"{e.name}: dimensions differ from the first episode (action {e.action.shape[1]} vs {da})")
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    lens = [len(e.action) for e in episodes]
    ep_col = np.repeat(np.arange(len(episodes), dtype=np.int64), lens)
    fi_col = np.concatenate([np.arange(n, dtype=np.int64) for n in lens])
    ts_col = np.concatenate([np.asarray(e.timestamps[:n], dtype=np.float64) for e, n in zip(episodes, lens)])
    ti_col = np.zeros(len(ep_col), dtype=np.int64)
    action_all = np.concatenate([e.action for e in episodes])
    state_all = np.concatenate(states) if has_state else None

    def _list_col(a: np.ndarray):
        # (N, d) -> list<double> without a per-row Python list
        d = a.shape[1]
        offsets = pa.array(np.arange(0, a.size + 1, d, dtype=np.int32))
        return pa.ListArray.from_arrays(offsets, pa.array(np.ascontiguousarray(a).reshape(-1)))

    cols = {
        "episode_index": pa.array(ep_col, type=pa.int64()),
        "frame_index": pa.array(fi_col, type=pa.int64()),
        "timestamp": pa.array(ts_col, type=pa.float64()),
        "task_index": pa.array(ti_col, type=pa.int64()),
        "action": _list_col(action_all),
    }
    if has_state:
        assert state_all is not None
        cols["observation.state"] = _list_col(state_all)
    pq.write_table(pa.table(cols), root / "data" / "chunk-000" / "file-000.parquet")

    ep_arr = ep_col
    feats: list[tuple[str, np.ndarray]] = [("action", action_all)]
    if state_all is not None:
        feats.append(("observation.state", state_all))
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
        # what a converted source cannot carry; checks that need these skip or see no data
        "conversion_notes": ["no video streams", "no task descriptions", "unlabeled single task"],
        **extra,
    }, indent=2))
    return root


def _estimate_fps(episodes: list[RawEpisode]) -> float | None:
    dts = np.concatenate([np.diff(e.timestamps) for e in episodes if len(e.timestamps) > 1] or [np.array([])])
    dts = dts[dts > 0]
    return float(round(1.0 / np.median(dts), 3)) if len(dts) else None


def convert_to_lerobot(path: Path, fmt: str | None = None, workdir: Path | None = None,
                       max_episodes: int | None = None) -> Path:
    """Convert an HDF5 / MCAP source into a temporary LeRobot v3 directory.

    max_episodes caps the conversion itself (an even spread over the sorted
    files / demos), so a large source is never read in full for a bounded audit.
    The temporary directory is removed when the process exits."""
    fmt = fmt or detect_format(path)
    sampled = max_episodes is not None and fmt is not None and _has_more_episodes(path, fmt, max_episodes)
    if fmt == "hdf5":
        episodes, fps = _hdf5_episodes(path, max_episodes)
    elif fmt == "mcap":
        episodes, fps = _mcap_episodes(path, max_episodes)
    else:
        raise FormatError(f"{path}: not an HDF5 or MCAP source")
    assumed = False
    if fps is None:
        fps = _estimate_fps(episodes) if fmt == "mcap" else None
    if fps is None:
        fps, assumed = DEFAULT_FPS, True
    extra: dict = {}
    if sampled:
        extra["sampled_source"] = True
    dropped = sum(e.dropped_frames for e in episodes)
    if dropped:
        extra["frames_without_command"] = dropped
    if fmt == "mcap":
        tp = next((e.topics for e in episodes if e.topics), None)
        if tp:
            extra["source_topics"] = {"state": tp[0], "action": tp[1]}
        held = [e.held_fraction for e in episodes if e.held_fraction is not None]
        if held:
            extra["action_held_fraction"] = round(float(np.mean(held)), 4)
    if workdir is None:
        root = Path(tempfile.mkdtemp(prefix=f"kinema-{fmt}-"))
        atexit.register(shutil.rmtree, root, ignore_errors=True)
    else:
        root = workdir
    return write_lerobot(episodes, root, fps, fmt, fps_assumed=assumed, extra=extra)
