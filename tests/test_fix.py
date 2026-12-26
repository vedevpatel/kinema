"""`kinema fix`: stale stats are recomputed into a copy; the source is never edited."""

import hashlib
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kinema.cli import main
from kinema.dataset import DatasetError
from kinema.fix import fix_stats
from kinema.fixtures.synth import make_dataset

EPISODES = "meta/episodes/chunk-000/file-000.parquet"
DATA = "data/chunk-000/file-000.parquet"


def digest(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def stats_of(root):
    return json.loads((root / "meta" / "stats.json").read_text())


def frames(root, feature):
    return np.array(pq.read_table(root / DATA).column(feature).to_pylist(), dtype=np.float64)


def set_column(path, name, values):
    table = pq.read_table(path)
    i = table.column_names.index(name)
    pq.write_table(table.set_column(i, name, pa.array(values, type=table.schema.field(i).type)), path)


def test_stale_stats_json_is_recomputed_into_a_copy(tmp_path):
    src = make_dataset(tmp_path / "src", defects=["stats-drift"])
    before = digest(src)
    report = fix_stats(str(src), str(tmp_path / "out"))

    assert digest(src) == before
    assert report.ok and report.before != "PASS" and report.after == "PASS"
    x = frames(tmp_path / "out", "action")
    stored = stats_of(tmp_path / "out")["action"]
    np.testing.assert_allclose(stored["mean"], x.mean(axis=0))
    np.testing.assert_allclose(stored["std"], x.std(axis=0))
    # only stats.json was wrong, so nothing else changes
    after = digest(tmp_path / "out")
    assert [k for k in before if before[k] != after[k]] == ["meta/stats.json"]


def test_healthy_dataset_is_left_byte_identical(tmp_path):
    src = make_dataset(tmp_path / "src")
    report = fix_stats(str(src), str(tmp_path / "out"))
    assert report.changed == [] and report.episodes_changed == 0
    assert digest(tmp_path / "out") == digest(src)


def test_wrong_per_episode_stats_and_stale_quantiles(tmp_path):
    src = make_dataset(tmp_path / "src")
    x = frames(src, "action")
    table = pq.read_table(src / EPISODES)
    mins = table.column("stats/action/min").to_pylist()
    mins[2] = [v - 50 for v in mins[2]]
    set_column(src / EPISODES, "stats/action/min", mins)
    stats = stats_of(src)
    stats["action"]["mean"] = [v + 5 for v in stats["action"]["mean"]]
    stats["action"]["q99"] = [123.0] * x.shape[1]
    (src / "meta" / "stats.json").write_text(json.dumps(stats))

    report = fix_stats(str(src), str(tmp_path / "out"))
    assert report.ok and report.episodes_changed == 1
    fixed = pq.read_table(tmp_path / "out" / EPISODES)
    assert fixed.schema.equals(table.schema)
    row = x[pq.read_table(src / DATA).column("episode_index").to_numpy() == 2]
    np.testing.assert_allclose(fixed.column("stats/action/min").to_pylist()[2], row.min(axis=0))
    np.testing.assert_allclose(stats_of(tmp_path / "out")["action"]["q99"], np.quantile(x, 0.99, axis=0))


def test_quantiles_alone_do_not_trigger_a_rewrite(tmp_path):
    src = make_dataset(tmp_path / "src")
    stats = stats_of(src)
    stats["action"]["q50"] = [0.25] * len(stats["action"]["mean"])
    (src / "meta" / "stats.json").write_text(json.dumps(stats))
    assert fix_stats(str(src), str(tmp_path / "out")).changed == []


def test_dry_run_writes_nothing(tmp_path):
    src = make_dataset(tmp_path / "src", defects=["stats-drift"])
    before = digest(src)
    report = fix_stats(str(src), None, dry_run=True)
    assert report.changed and report.output is None
    assert digest(src) == before and os.listdir(tmp_path) == ["src"]


@pytest.mark.parametrize("where", ["src", "src/sub", "."])
def test_output_may_not_overlap_the_source(tmp_path, where):
    src = make_dataset(tmp_path / "src", defects=["stats-drift"])
    before = digest(src)
    with pytest.raises(DatasetError):
        fix_stats(str(src), str(tmp_path / where))
    assert digest(src) == before


def test_existing_output_is_not_overwritten(tmp_path):
    src = make_dataset(tmp_path / "src")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "keep.txt").write_text("mine")
    with pytest.raises(DatasetError, match="already exists"):
        fix_stats(str(src), str(tmp_path / "out"))
    assert (tmp_path / "out" / "keep.txt").read_text() == "mine"


def test_linked_and_read_only_source_files_become_private_copies(tmp_path):
    src = make_dataset(tmp_path / "src", defects=["stats-drift"])
    blob = tmp_path / "blob.json"  # the HF cache layout: a symlink to a read-only blob
    (src / "meta" / "stats.json").rename(blob)
    blob.chmod(0o444)
    (src / "meta" / "stats.json").symlink_to(blob)
    original = blob.read_bytes()

    assert fix_stats(str(src), str(tmp_path / "out")).ok
    assert blob.read_bytes() == original
    assert not (tmp_path / "out" / "meta" / "stats.json").is_symlink()


def test_missing_frames_refuse_and_leave_no_output(tmp_path):
    src = make_dataset(tmp_path / "src", defects=["stats-drift"])
    table = pq.read_table(src / DATA)
    pq.write_table(table.slice(0, table.num_rows - 3), src / DATA)
    with pytest.raises(DatasetError, match="rows"):
        fix_stats(str(src), str(tmp_path / "out"))
    assert os.listdir(tmp_path) == ["src"]


def test_nan_feature_is_left_alone_and_reported(tmp_path, capsys):
    src = make_dataset(tmp_path / "src", defects=["nan"])
    report_path = tmp_path / "r.json"
    code = main(["fix", str(src), "-o", str(tmp_path / "out"), "--json", str(report_path)])
    report = json.loads(report_path.read_text())
    assert code == 1 and report["unfixed"] and not report["ok"]
    for line in report["unfixed"]:
        feature = line.split(":")[0]
        assert stats_of(tmp_path / "out")[feature] == stats_of(src)[feature]


@pytest.mark.parametrize("missing_stats", [False, True])
def test_v21_per_episode_jsonl(tmp_path, missing_stats):
    root = tmp_path / "v21"
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    rng = np.random.default_rng(0)
    episodes, stats = [], []
    for ep in range(3):
        x = rng.standard_normal((40, 2))
        pq.write_table(pa.table({
            "episode_index": [ep] * 40, "frame_index": list(range(40)),
            "timestamp": [i / 10 for i in range(40)],
            "observation.state": x.tolist(), "action": x.tolist()}),
            root / "data" / "chunk-000" / f"episode_{ep:06d}.parquet")
        right = {"mean": x.mean(axis=0).tolist(), "std": x.std(axis=0).tolist(),
                 "min": x.min(axis=0).tolist(), "max": x.max(axis=0).tolist(), "count": [40]}
        wrong = {**right, "mean": [v + 3 for v in right["mean"]]} if ep == 1 else right
        episodes.append({"episode_index": ep, "length": 40, "tasks": ["t"]})
        stats.append({"episode_index": ep, "stats": {"observation.state": right, "action": wrong}})
    feature = {"dtype": "float64", "shape": [2], "names": None}
    (root / "meta" / "info.json").write_text(json.dumps(
        {"codebase_version": "v2.1", "fps": 10, "features": {"observation.state": feature, "action": feature}}))
    if missing_stats:
        stats[0]["stats"].pop("action")
    for name, rows in (("episodes", episodes), ("episodes_stats", stats)):
        (root / "meta" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    report = fix_stats(str(root), str(tmp_path / "out"))
    assert report.ok is not missing_stats and report.episodes_changed == 1
    assert bool(report.unfixed) is missing_stats
    assert not (tmp_path / "out" / "meta" / "stats.json").exists()
    fixed = [json.loads(line) for line in (tmp_path / "out" / "meta" / "episodes_stats.jsonl").read_text().splitlines()]
    assert fixed[0] == stats[0] and fixed[2] == stats[2]
    x = np.array(pq.read_table(root / "data" / "chunk-000" / "episode_000001.parquet").column("action").to_pylist())
    np.testing.assert_allclose(fixed[1]["stats"]["action"]["mean"], x.mean(axis=0))


@pytest.mark.parametrize("mode", ["dry-run", "copy"])
@pytest.mark.parametrize("filename", ["meta/stats.json", "new.json"])
def test_report_destination_cannot_change_source(tmp_path, mode, filename):
    src = make_dataset(tmp_path / "src", defects=["stats-drift"])
    before = digest(src)
    out = tmp_path / "out"
    args = ["--dry-run"] if mode == "dry-run" else ["--output", str(out)]
    assert main(["fix", str(src), *args, "--json", str(src / filename)]) == 2
    assert digest(src) == before
    assert not out.exists()


def test_report_never_replaces_an_existing_file(tmp_path):
    src = make_dataset(tmp_path / "src")
    summary = tmp_path / "report.json"
    summary.write_text("existing report")
    assert main(["fix", str(src), "--dry-run", "--json", str(summary)]) == 2
    assert summary.read_text() == "existing report"


def test_repeated_frame_id_is_not_a_complete_episode(tmp_path):
    src = make_dataset(tmp_path / "src")
    idx = pq.read_table(src / DATA).column("frame_index").to_pylist()
    idx[1] = idx[0]
    set_column(src / DATA, "frame_index", idx)
    before = digest(src)
    with pytest.raises(DatasetError, match="missing, duplicate or invalid frame indices"):
        fix_stats(str(src), str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()
    assert digest(src) == before


def test_info_count_disagreement_refuses(tmp_path):
    src = make_dataset(tmp_path / "src")
    path = src / "meta" / "info.json"
    info = json.loads(path.read_text())
    info["total_frames"] += 1
    path.write_text(json.dumps(info))
    with pytest.raises(DatasetError, match="total_frames disagrees"):
        fix_stats(str(src), str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_stats_can_repair_a_nonfinite_count_with_strict_json_report(tmp_path):
    src = make_dataset(tmp_path / "src")
    stats = stats_of(src)
    stats["action"]["count"] = [float("nan")]
    (src / "meta" / "stats.json").write_text(json.dumps(stats))
    out = tmp_path / "out"
    report_path = tmp_path / "result.json"
    assert main(["fix", str(src), "--output", str(out), "--json", str(report_path)]) == 0
    assert stats_of(out)["action"]["count"] == [len(frames(src, "action"))]
    assert "NaN" not in report_path.read_text()


def test_low_memory_budget_refuses_without_publishing(tmp_path, monkeypatch):
    src = make_dataset(tmp_path / "src")
    monkeypatch.setenv("KINEMA_FRAME_BUDGET_BYTES", "10")
    with pytest.raises(DatasetError, match="estimated stats repair memory"):
        fix_stats(str(src), str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_parquet_scalar_count_keeps_schema_and_video_bytes(tmp_path):
    src = make_dataset(tmp_path / "src")
    table = pq.read_table(src / EPISODES)
    col = "stats/action/count"
    i = table.column_names.index(col)
    count = [v[0] for v in table.column(col).to_pylist()]
    count[1] -= 1
    metadata = {b"test": b"kept"}
    field = pa.field(col, pa.int64(), nullable=False, metadata=metadata)
    table = table.set_column(i, field, pa.array(count)).replace_schema_metadata(metadata)
    pq.write_table(table, src / EPISODES)
    video = src / "videos" / "camera" / "file-000.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"opaque video bytes; repair must not touch these")
    out = tmp_path / "out"
    assert fix_stats(str(src), str(out)).ok
    repaired = pq.read_table(out / EPISODES)
    assert repaired.schema.equals(table.schema, check_metadata=True)
    assert repaired.column(col)[1].as_py() == count[1] + 1
    assert (out / video.relative_to(src)).read_bytes() == video.read_bytes()
    assert fix_stats(str(out), None, dry_run=True).episodes_changed == 0


def test_exact_whole_dataset_quantiles_across_shards(tmp_path):
    src = make_dataset(tmp_path / "src", shards=3, defects=["stats-drift"])
    x = np.concatenate([np.array(pq.read_table(p).column("action").to_pylist())
                        for p in sorted((src / "data").rglob("*.parquet"))])
    stats = stats_of(src)
    stats["action"]["q99"] = [123.0] * x.shape[1]
    (src / "meta" / "stats.json").write_text(json.dumps(stats))
    out = tmp_path / "out"
    assert fix_stats(str(src), str(out)).ok
    np.testing.assert_allclose(stats_of(out)["action"]["q99"], np.quantile(x, 0.99, axis=0))


def test_repair_refuses_disagreement_between_episode_and_shard(tmp_path):
    src = make_dataset(tmp_path / "src", shards=2, defects=["stale-file-pointer"])
    with pytest.raises(DatasetError, match="does not hold the episodes assigned"):
        fix_stats(str(src), str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()
