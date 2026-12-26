"""`kinema fix`: recompute a dataset's stored stats into a copy.

The source is only ever read. The copy is built in a temporary directory
beside the output and renamed into place once every file is written, so a
failed run leaves nothing that looks like a repaired dataset.

Stats are recomputed from the frame data for every numeric feature that
already has stored stats (observation.state and action get them even when
missing from meta/stats.json). Image and video stats are kept as they are:
recomputing them means decoding every video.

This module decides no verdict, so it is deliberately outside the engine
fingerprint (engine.py): changing it does not make board rows stale.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from kinema.checks.base import CheckConfig, Severity
from kinema.checks.stats_drift import StatsDriftCheck, flat_in_data, noise_floor, std_floored
from kinema.dataset import (
    _ALIASES,
    ACTION_KEY,
    STATE_KEY,
    DatasetError,
    _column,
    _extract_zip,
    _hub_address,
    _load_episode_meta,
    _meta_shard_map,
    load_dataset,
)
from kinema.stats import aggregate

_BASE = ("mean", "std", "min", "max", "count")
_QUANTILE = re.compile(r"^q\d\d$")
_SKIP_DTYPES = ("image", "video", "string", "language")
# How far off a stored value must be to count as wrong: well under stats-drift's
# WARN lines (mean 0.1 std devs, std 5%, min/max 1% of range), well over the
# float32 rounding converters leave behind (about 0.1% on real datasets)
_WRONG_MEAN_SIGMA = 0.01
_WRONG_STD = 0.01
_WRONG_RANGE = 0.001


@dataclass
class FixReport:
    source: str
    output: str | None = None
    revision: str | None = None
    episodes: int = 0
    frames: int = 0
    # {feature, stat, dims, worst_dim, stored, recomputed} for meta/stats.json
    changed: list[dict] = field(default_factory=list)
    episodes_changed: int = 0  # episodes whose per-episode stats were wrong
    episode_features: dict = field(default_factory=dict)  # feature -> episodes wrong
    stored_frames: dict = field(default_factory=dict)  # feature -> meta/stats.json count, if wrong
    stats_json_written: bool = False
    episode_stats_written: bool = False
    floors_kept: list[str] = field(default_factory=list)
    unfixed: list[str] = field(default_factory=list)
    before: str = ""
    after: str = ""
    remaining: list[str] = field(default_factory=list)  # stats-drift on the copy

    @property
    def ok(self) -> bool:
        return not self.unfixed and not self.remaining

    def to_dict(self) -> dict:
        return {**asdict(self), "ok": self.ok}


# --- source and output ---------------------------------------------------

def _check_output(output: Path, source: Path | None) -> None:
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise DatasetError(f"{output} already exists; give a new or empty directory")
    if source is not None:
        out, src = output.resolve(), source.resolve()
        if out == src or src in out.parents or out in src.parents:
            raise DatasetError("the output must be outside the source dataset: the original is never edited")


def _download(source: str, dest: Path | None) -> tuple[Path, str | None]:
    """Fetch a Hub dataset at one pinned commit. With ``dest`` the whole
    dataset (videos included) lands there as real files; without it (dry
    run) only metadata and frame data go to the Hub cache."""
    from huggingface_hub import HfApi, snapshot_download

    repo, revision, sub = _hub_address(source)
    prefix = f"{sub}/" if sub else ""
    try:
        meta = HfApi().dataset_info(repo, revision=revision, files_metadata=True)
        sha = meta.sha
        if dest is not None:
            need = sum(f.size or 0 for f in meta.siblings or [] if f.rfilename.startswith(prefix))
            free = shutil.disk_usage(dest).free
            if need > free:
                raise DatasetError(f"the copy needs {need / 1e9:.1f} GB (videos included) and only "
                                   f"{free / 1e9:.1f} GB is free beside the output; use a bigger disk "
                                   "or --dry-run")
        patterns: list[str] | None = [f"{prefix}*"] if sub else None
        if dest is None:
            patterns = [f"{prefix}meta/**", f"{prefix}data/**"]
        root = Path(snapshot_download(repo_id=repo, repo_type="dataset", revision=sha,
                                      allow_patterns=patterns,
                                      local_dir=None if dest is None else str(dest)))
    except DatasetError:
        raise
    except Exception as e:  # noqa: BLE001 - surface a clean message
        raise DatasetError(f"could not download {repo} from the Hugging Face Hub: {e}")
    if sub:
        root = root / sub
        if not root.is_dir():
            raise DatasetError(f"{repo}//{sub}: nothing under {sub!r} in the repo")
    return root, sha


# --- reading frames ------------------------------------------------------

def _data_files(root: Path) -> list[Path]:
    shard_map = _meta_shard_map(root)
    if shard_map:
        # the metadata is authoritative: stale files under data/ are not frames
        missing = sorted({rel for rel in shard_map.values() if not (root / rel).is_file()})
        if missing:
            raise DatasetError(f"{len(missing)} data file(s) named by the metadata are missing, e.g. {missing[0]}")
        return sorted({root / rel for rel in shard_map.values()})
    return sorted(root.glob("data/**/*.parquet"))


def _values(table: pa.Table, name: str) -> np.ndarray:
    """(rows, width) float64 for a scalar, vector or nested-list column."""
    typ = table.column(name).type
    while pa.types.is_list(typ) or pa.types.is_fixed_size_list(typ) or pa.types.is_large_list(typ):
        typ = typ.value_type
        if pa.types.is_list(typ) or pa.types.is_fixed_size_list(typ) or pa.types.is_large_list(typ):
            rows = [np.asarray(v, dtype=np.float64).ravel() for v in table.column(name).to_pylist()]
            return np.stack(rows)
    arr = _column(table, name)
    assert arr is not None
    return arr.reshape(-1, 1) if arr.ndim == 1 else arr


def _quantile_keys(entry: dict) -> list[str]:
    return [k for k in entry if _QUANTILE.match(k)]


def _compute(x: np.ndarray, quantiles: list[str]) -> dict[str, np.ndarray]:
    out = {"mean": x.mean(axis=0), "std": x.std(axis=0), "min": x.min(axis=0),
           "max": x.max(axis=0), "count": np.array([float(len(x))])}
    if quantiles:
        out.update(zip(quantiles, np.quantile(x, [int(q[1:]) / 100 for q in quantiles], axis=0)))
    return out


def _recompute(root: Path, feats: list[str], quantiles: dict[str, list[str]],
               lengths: dict[int, int]) -> tuple[dict, dict, dict, int]:
    """(per-episode stats, dataset stats, {feature: why not}, frame count)."""
    per_ep: dict[int, dict[str, dict]] = {}
    values: dict[str, list[np.ndarray]] = {f: [] for f in feats if quantiles.get(f)}
    bad: dict[str, str] = {}
    frames = 0
    for path in _data_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            names = set(pq.read_schema(path).names)
            table = pq.read_table(path, columns=["episode_index", *[f for f in feats if f in names and f != "episode_index"]])
        except (OSError, pa.ArrowInvalid) as e:
            raise DatasetError(f"cannot read {rel} ({e}); stats from part of the data would be wrong")
        absent = [f for f in feats if f not in names]
        if absent:
            raise DatasetError(f"{rel} has no column {absent[0]!r} although the dataset declares it")
        eps = table.column("episode_index").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64).ravel()
        frames += len(eps)
        order = np.argsort(eps, kind="stable")
        ids, starts = np.unique(eps[order], return_index=True)
        groups = [(int(e), rows) for e, rows in zip(ids, np.split(order, starts[1:]))]
        for ep, rows in groups:
            if ep not in lengths:
                raise DatasetError(f"{rel} holds episode {ep}, which the metadata does not list")
            if ep in per_ep:
                raise DatasetError(f"episode {ep} is split across data files")
            if lengths[ep] != len(rows):
                raise DatasetError(f"episode {ep} has {len(rows)} rows but the metadata says {lengths[ep]}; "
                                   "fix the data before recomputing stats")
            per_ep[ep] = {}
        for feat in feats:
            try:
                x = _values(table, feat)
            except (ValueError, TypeError, pa.ArrowInvalid) as e:
                bad[feat] = f"its values cannot be read as numbers ({e})"
                continue
            if not np.isfinite(x).all():
                bad[feat] = "the data holds NaN, inf or null values"
                continue
            if feat in values:
                values[feat].append(x)
            for ep, rows in groups:
                per_ep[ep][feat] = _compute(x[rows], quantiles.get(feat, []))
    missing = sorted(set(lengths) - set(per_ep))
    if missing:
        raise DatasetError(f"{len(missing)} episode(s) have no frames (e.g. {missing[0]}); "
                           "stats from part of the data would be wrong")
    total: dict[str, dict] = {}
    for feat in feats:
        if feat in bad:
            continue
        agg = aggregate([per_ep[e][feat] for e in sorted(per_ep)])
        if agg is None:
            bad[feat] = "its width differs between episodes"
            continue
        if feat in values:
            # exact dataset quantiles: they cannot be pooled from per-episode ones
            every = np.concatenate(values.pop(feat))
            keys = quantiles[feat]
            agg.update(zip(keys, np.quantile(every, [int(q[1:]) / 100 for q in keys], axis=0)))
        total[feat] = agg
    return per_ep, total, bad, frames


# --- comparing and writing -----------------------------------------------

def _flat(value) -> np.ndarray | None:
    try:
        return np.asarray(value, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None


def _keep_floor(old: dict, new: dict) -> int:
    """Converters store a minimum std on near-constant channels so that
    normalizing never divides by ~0. Keep it. Returns how many dims."""
    stored = _flat(old.get("std")) if old.get("std") is not None else None
    if stored is None or stored.shape != new["std"].shape:
        return 0
    floored = std_floored(new["std"], stored)
    new["std"] = np.where(floored, stored, new["std"])
    return int(floored.sum())


def _differences(old: dict, new: dict, whole: dict | None = None) -> list[dict]:
    """Stored values that are wrong by enough to matter.

    "Matter" is measured against the whole dataset's spread (``whole``), also
    for one episode's entry: that is the scale training normalizes on."""
    whole = whole or new
    out = []
    scale = noise_floor(whole)
    for stat, value in new.items():
        if old.get(stat) is None:
            out.append({"stat": stat, "dims": int(value.size), "worst_dim": 0, "stored": None,
                        "recomputed": float(value[0])})
            continue
        stored = _flat(old[stat])
        if stored is None or stored.shape != value.shape:
            out.append({"stat": stat, "dims": int(value.size), "worst_dim": 0, "stored": None,
                        "recomputed": float(value[0])})
            continue
        if stat == "count":
            tol: np.ndarray | float = 0.0
        else:
            rng = whole["max"] - whole["min"]
            if stat == "mean":
                tol = _WRONG_MEAN_SIGMA * np.maximum(whole["std"], 1e-3 * rng)
            elif stat == "std":
                tol = _WRONG_STD * whole["std"]
            else:
                tol = _WRONG_RANGE * rng
            tol = np.maximum(tol, np.maximum(scale, 1e-12))
        gap = np.abs(stored - value)
        wrong = ~(gap <= tol)
        if stat == "std":
            # a dim that does not move normalizes to a constant whatever its
            # std says: converter rounding noise, not a repair
            wrong &= ~(flat_in_data(whole) & np.isfinite(stored))
        if wrong.any():
            rel = np.where(wrong, np.nan_to_num(gap / np.maximum(tol, 1e-300), nan=np.inf), -1.0)
            d = int(np.argmax(rel))
            out.append({"stat": stat, "dims": int(wrong.sum()), "worst_dim": d,
                        "stored": float(stored[d]), "recomputed": float(value[d])})
    return out


def _stale(old: dict, new: dict, whole: dict | None = None) -> list[dict]:
    """Everything to rewrite in one feature's entry, or nothing.

    mean, std, min, max and count are exact numbers, so they decide whether
    the entry is wrong. Quantiles are estimated differently by every
    converter and never trigger a rewrite alone; once an entry is wrong they
    are replaced with the rest, since they came from the same pass."""
    diffs = _differences(old, new, whole)
    return diffs if any(d["stat"] in _BASE for d in diffs) else []


def _nested(value: np.ndarray, stat: str, old, shape: list[int]) -> list:
    """The new value in the layout the stored one used."""
    if stat == "count":
        return [int(value[0])]
    for candidate in (old, np.empty(shape) if shape else None):
        if candidate is not None:
            try:
                arr = np.asarray(candidate)
            except ValueError:
                continue
            if arr.size == value.size:
                return value.reshape(arr.shape or (1,)).tolist()
    return value.tolist()


def _is_integral(value) -> bool:
    return bool(np.all(np.mod(np.asarray(value, dtype=np.float64), 1) == 0))


def _typed(values: list, old_type: pa.DataType) -> pa.Array:
    leaf = old_type
    while pa.types.is_list(leaf) or pa.types.is_large_list(leaf) or pa.types.is_fixed_size_list(leaf):
        leaf = leaf.value_type
    if (pa.types.is_integer(leaf) or pa.types.is_boolean(leaf)) and all(_is_integral(v) for v in values):
        cast = bool if pa.types.is_boolean(leaf) else int
        def convert(v):
            return [convert(i) for i in v] if isinstance(v, list) else cast(v)
        return pa.array([convert(v) for v in values], type=old_type)
    if pa.types.is_floating(leaf):
        return pa.array(values, type=old_type)
    return pa.array(values)  # an integer column that now holds a mean


def _write_episode_parquet(root: Path, updates: dict[int, dict], shapes: dict[str, list[int]]) -> None:
    for path in sorted((root / "meta" / "episodes").glob("**/*.parquet")):
        pf = pq.ParquetFile(path)
        table = pf.read()
        eps = table.column("episode_index").to_pylist()
        touched = False
        for i, name in enumerate(table.column_names):
            parts = name.split("/")
            if len(parts) != 3 or parts[0] != "stats" or parts[1] not in shapes:
                continue
            _, feat, stat = parts
            column = table.column(i).to_pylist()
            new = [_nested(updates[e][feat][stat], stat, column[r], shapes[feat])
                   if feat in updates.get(e, {}) and stat in updates[e][feat] else column[r]
                   for r, e in enumerate(eps)]
            array = _typed(new, table.schema.field(i).type)
            table = table.set_column(i, pa.field(name, array.type), array)
            touched = True
        if touched:
            codec = pf.metadata.row_group(0).column(0).compression.lower() if pf.metadata.num_row_groups else "snappy"
            pq.write_table(table, path, compression="none" if codec == "uncompressed" else codec)


def _write_episode_jsonl(path: Path, updates: dict[int, dict], shapes: dict[str, list[int]]) -> None:
    lines = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        stats = rec.get("stats") or {}
        for feat, new in updates.get(int(rec["episode_index"]), {}).items():
            entry = stats.get(feat)
            if entry is None:
                continue
            for stat in entry:
                if stat in new:
                    entry[stat] = _nested(new[stat], stat, entry[stat], shapes[feat])
        lines.append(json.dumps(rec))
    path.write_text("\n".join(lines) + "\n")


def _stored_episode_stats(root: Path, feats: list[str]) -> dict[int, dict[str, dict]]:
    out: dict[int, dict[str, dict]] = {}
    ep_dir = root / "meta" / "episodes"
    jsonl = root / "meta" / "episodes_stats.jsonl"
    if ep_dir.is_dir():
        for path in sorted(ep_dir.glob("**/*.parquet")):
            cols = [c for c in pq.read_schema(path).names
                    if c.count("/") == 2 and c.startswith("stats/") and c.split("/")[1] in feats]
            if not cols:
                continue
            table = pq.read_table(path, columns=["episode_index", *cols]).to_pydict()
            for r, ep in enumerate(table["episode_index"]):
                for c in cols:
                    _, feat, stat = c.split("/")
                    if (stat in _BASE or _QUANTILE.match(stat)) and table[c][r] is not None:
                        out.setdefault(int(ep), {}).setdefault(feat, {})[stat] = table[c][r]
    elif jsonl.exists():
        for line in jsonl.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            for feat, entry in (rec.get("stats") or {}).items():
                if feat in feats and isinstance(entry, dict):
                    out.setdefault(int(rec["episode_index"]), {})[feat] = entry
    return out


def _stats_drift(root: Path) -> tuple[str, list[str]]:
    ctx = load_dataset(str(root))
    result = StatsDriftCheck().run(ctx, CheckConfig())
    return result.verdict.name.replace("OK", "PASS"), [
        f.message for f in result.findings if f.severity in (Severity.WARN, Severity.FAIL)]


def _repair(root: Path, report: FixReport, write: bool) -> None:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise DatasetError(f"{root} is not a LeRobot dataset (meta/info.json missing); "
                           "kinema fix does not edit HDF5 or MCAP files")
    info = json.loads(info_path.read_text())
    episodes = _load_episode_meta(root)
    lengths = {e.index: e.length for e in episodes}
    if not lengths:
        raise DatasetError("the metadata lists no episodes")
    if len(lengths) != len(episodes):
        raise DatasetError("the metadata lists some episodes twice; fix that before recomputing stats")

    stats_path = root / "meta" / "stats.json"
    stats_json = json.loads(stats_path.read_text()) if stats_path.is_file() else {}
    features = info.get("features") or {}
    ep_dir = root / "meta" / "episodes"
    ep_columns: set[str] = set()
    if ep_dir.is_dir():
        for path in ep_dir.glob("**/*.parquet"):
            ep_columns.update(c.split("/")[1] for c in pq.read_schema(path).names
                              if c.startswith("stats/") and c.count("/") == 2)
    jsonl = root / "meta" / "episodes_stats.jsonl"
    if jsonl.is_file():
        for line in jsonl.read_text().splitlines():
            if line.strip():
                ep_columns.update((json.loads(line).get("stats") or {}))
    main = {n for names in (_ALIASES[STATE_KEY], _ALIASES[ACTION_KEY]) for n in names}
    main |= {n for n in features if n.startswith(("action.", "actions.", "observation.state.",
                                                   "observation.states."))}
    feats = [n for n, f in features.items()
             if (f or {}).get("dtype") not in _SKIP_DTYPES and (n in stats_json or n in ep_columns or n in main)]
    if not feats:
        raise DatasetError("no numeric feature to recompute stats for")

    stored_eps = _stored_episode_stats(root, feats)
    quantiles = {}
    for feat in feats:
        keys = set(_quantile_keys(stats_json.get(feat) or {}))
        for rec in stored_eps.values():
            keys.update(_quantile_keys(rec.get(feat) or {}))
        quantiles[feat] = sorted(keys)

    per_ep, total, bad, report.frames = _recompute(root, feats, quantiles, lengths)
    report.episodes = len(per_ep)
    report.unfixed = [f"{feat}: left as stored, {why}" for feat, why in sorted(bad.items())]
    shapes = {f: list((features[f] or {}).get("shape") or []) for f in total}

    floors: dict[str, int] = {}
    updates: dict[int, dict] = {}
    for ep, rec in stored_eps.items():
        for feat, old in rec.items():
            if feat not in total or ep not in per_ep:
                continue
            new = per_ep[ep][feat]
            _keep_floor(old, new)
            # only what was stored: never invent a per-episode stat
            kept = {k: v for k, v in new.items() if k in old}
            if _stale(old, kept, total[feat]):
                updates.setdefault(ep, {})[feat] = kept
                report.episode_features[feat] = report.episode_features.get(feat, 0) + 1
    report.episodes_changed = len(updates)

    new_json = dict(stats_json)
    for feat, new in total.items():
        entry_now = stats_json.get(feat)
        # LeRobot v2.1 aggregates per-episode stats and never needs the file
        v21 = str(info.get("codebase_version", "")).startswith("v2.1")
        if entry_now is None and (feat not in main or (v21 and not stats_json)):
            continue
        old = entry_now or {}
        n_floored = _keep_floor(old, new)
        if n_floored:
            floors[feat] = n_floored
        wanted = {k: v for k, v in new.items() if k in _BASE or k in old}
        diffs = _stale(old, wanted)
        if not diffs:
            continue
        count = _flat(old.get("count")) if old.get("count") is not None else None
        if count is not None and count.size == 1 and int(count[0]) != int(new["count"][0]):
            report.stored_frames[feat] = int(count[0])
        report.changed += [{"feature": feat, **d} for d in diffs]
        entry = dict(old)
        for stat, value in wanted.items():  # one pass over the data, all of it
            entry[stat] = _nested(value, stat, old.get(stat), shapes[feat])
        new_json[feat] = entry
    report.floors_kept = [f"{feat}: {n} near-constant dim(s)" for feat, n in floors.items()]
    report.stats_json_written = new_json != stats_json
    report.episode_stats_written = bool(updates)

    if not write:
        return
    if report.stats_json_written:
        stats_path.write_text(json.dumps(new_json, indent=4) + "\n")
    if updates:
        if ep_dir.is_dir():
            _write_episode_parquet(root, updates, shapes)
        else:
            _write_episode_jsonl(jsonl, updates, shapes)


def fix_stats(source: str, output: str | None, dry_run: bool = False) -> FixReport:
    """Recompute ``source``'s stats into ``output``. With ``dry_run`` nothing
    is written and the report says what would change."""
    if not dry_run and not output:
        raise DatasetError("give --output DIR for the repaired copy (or --dry-run)")
    src = source.strip()
    forced_hub = src.startswith("hf://")
    if forced_hub:
        src = src[len("hf://"):]
    local = None if forced_hub or not Path(src).expanduser().exists() else Path(src).expanduser()
    report = FixReport(source=source)
    out = None if dry_run or output is None else Path(output).expanduser()
    if out is not None:
        _check_output(out, local)
    if local is not None:
        if local.suffix == ".zip":
            local = _extract_zip(local)
        if not (local / "meta" / "info.json").is_file():
            raise DatasetError(f"{source} is not a LeRobot dataset directory (meta/info.json missing); "
                               "kinema fix does not edit HDF5 or MCAP files")
    elif "/" not in src:
        raise DatasetError(f"{source!r} is neither a local path nor a Hub repo id (owner/name)")

    if out is None:
        if local is not None:
            root = local
        else:
            root, report.revision = _download(src, None)
        report.before, _ = _stats_drift(root)
        _repair(root, report, write=False)
        return report

    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{out.name}.kinema-fix-", dir=out.parent))
    try:
        if local is not None:
            root = work / "dataset"
            # real files, never links back into the source; no .git, whose
            # remote would let a push from the copy reach the original
            shutil.copytree(local, root, ignore=shutil.ignore_patterns(".git", ".cache"))
            # HF cache files are read-only and copytree keeps their mode
            for path in root.rglob("*"):
                path.chmod(path.stat().st_mode | 0o200)
        else:
            root, report.revision = _download(src, work)
            shutil.rmtree(work / ".cache", ignore_errors=True)
        report.before, _ = _stats_drift(root)
        _repair(root, report, write=True)
        report.after, report.remaining = _stats_drift(root)
        if out.exists():
            out.rmdir()
        if root == work:  # mkdtemp makes it private; give it the usual mode
            umask = os.umask(0)
            os.umask(umask)
            root.chmod(0o777 & ~umask)
        os.rename(root, out)
        report.output = str(out)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return report


def render(report: FixReport) -> str:
    lines = [f"{report.source}: {report.episodes} episodes, {report.frames} frames read"]
    if report.revision:
        lines.append(f"Hub commit {report.revision}")
    verb = "would change" if report.output is None else "changed"
    if report.changed:
        lines.append(f"meta/stats.json {verb}:")
        by_feature: dict[str, list[dict]] = {}
        for c in report.changed:
            by_feature.setdefault(c["feature"], []).append(c)
        for feat, items in by_feature.items():
            first = next((c for c in items if c["stat"] == "mean"), items[0])
            was = "missing" if first["stored"] is None else f"{first['stored']:.6g}"
            covered = (f"; was computed from {report.stored_frames[feat]} of {report.frames} frames"
                       if feat in report.stored_frames else "")
            lines.append(f"  {feat}: {', '.join(c['stat'] for c in items)} (e.g. {first['stat']} dim "
                         f"{first['worst_dim']} {was} -> {first['recomputed']:.6g}){covered}")
    else:
        lines.append("meta/stats.json: nothing to change")
    lines.append(f"per-episode stats {verb}: {report.episodes_changed} episode(s)")
    lines += [f"  {feat}: {n} episode(s)" for feat, n in report.episode_features.items()]
    lines += [f"kept the stored protective std on {f}" for f in report.floors_kept]
    lines += [f"NOT FIXED {u}" for u in report.unfixed]
    lines.append("image and video stats are not recomputed")
    if report.output is None:
        lines.append(f"stats-drift now: {report.before}. Dry run: nothing written.")
    else:
        lines.append(f"stats-drift: {report.before} on the original, {report.after} on the copy")
        lines += [f"  still: {m}" for m in report.remaining]
        lines.append(f"repaired copy: {report.output} (the original was not modified)")
    return "\n".join(lines)
