#!/usr/bin/env python3
"""Generate short evidence clips for board findings that have video evidence.

Reads docs/data.json, selects FAIL/WARN findings from checks whose claims are
visible in the robot's own camera footage (visual quality, stuck actuators,
camera coverage), resolves the flagged episode's video on the Hub at the exact
audited revision, and cuts a few-second clip with ffmpeg over HTTP range
requests (no full dataset downloads).

Clips land in docs/clips/<page slug>/ with a manifest.json recording source
repo, revision, license, sha256 and byte size for every clip. The leaderboard
renderer (scripts/leaderboard.py) embeds manifest clips on the matching audit
pages; re-running this script after a nightly audit refreshes them.

License gate: a clip republishes a slice of someone else's dataset on kinema's
pages, so only datasets whose declared Hub license permits redistribution with
attribution are eligible. Missing, unclear or non-commercial licenses are
skipped and the reason is recorded in the manifest.

Free-compute posture: everything streams over HTTP ranges; nothing is
downloaded whole. Usage:

    python scripts/clips.py                      # full pass (bounded by --max-clips)
    python scripts/clips.py --only lerobot/FineART --max-clips 3   # pilot
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# Checks whose findings can be shown in a short camera clip.
CLIP_CHECKS = {"blank-video", "visual-quality", "stuck-actuator", "camera-coverage"}
SERIOUS = {"FAIL", "WARN"}

# Hub licenses that permit redistribution with attribution. Anything else
# (missing, "other", non-commercial, unknown) is skipped, never clipped.
LICENSE_ALLOWLIST = {
    "apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause",
    "cc-by-2.0", "cc-by-3.0", "cc-by-4.0", "cc-by-sa-3.0", "cc-by-sa-4.0",
    "odc-by-1.0", "pddl-1.0", "cdla-permissive-2.0", "wtfpl", "cc0-1.0",
}

HUB = "https://huggingface.co"
_PAGE_SLUG_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class ClipTask:
    repo_id: str
    slug: str
    revision: str
    fmt: str
    check: str
    severity: str
    camera: str | None      # None for stuck-actuator: resolved from info.json
    episode: int
    message: str


@dataclass
class ClipResult:
    file: str
    check: str
    camera: str
    episode: int
    severity: str
    license: str
    source_url: str
    source_revision: str
    sha256: str
    bytes: int
    caption: str


def select_tasks(rows: list[dict], max_clips: int, only: set[str] | None = None) -> list[ClipTask]:
    """Pick clip-eligible findings from serialized board rows, deterministically:
    FAIL before WARN, then board order; at most one clip per (row, check)."""
    tasks: list[ClipTask] = []
    rank = {"FAIL": 0, "WARN": 1}
    seen: set[tuple[str, str]] = set()
    candidates: list[tuple[int, int, ClipTask]] = []
    for order, r in enumerate(rows):
        repo_id = r.get("id")
        rep = r.get("report")
        if not repo_id or not isinstance(rep, dict):
            continue
        if only and repo_id not in only:
            continue
        if r.get("rlds") or str(repo_id).startswith("rlds/"):
            continue  # GCS/RLDS rows have no Hub video layout to resolve
        rev = r.get("revision") or ""
        fmt = rep.get("format_version") or ""
        for c in rep.get("checks") or []:
            if c.get("id") not in CLIP_CHECKS or c.get("verdict") not in SERIOUS:
                continue
            key = (repo_id, c["id"])
            if key in seen:
                continue
            for f in c.get("findings") or []:
                if f.get("severity") not in SERIOUS:
                    continue
                det = f.get("details") or {}
                eps = det.get("episodes") or []
                parsed = []
                for e in eps:
                    try:
                        parsed.append(int(e))
                    except (TypeError, ValueError):
                        continue
                if not parsed:
                    continue
                ep = int(sorted(parsed)[0])
                seen.add(key)
                candidates.append((rank[f["severity"]], order, ClipTask(
                    repo_id=repo_id, slug=repo_id.replace("/", "--"), revision=rev, fmt=fmt,
                    check=c["id"], severity=f["severity"],
                    camera=det.get("camera"), episode=ep,
                    message=str(f.get("message") or ""))))
                break  # one clip per (row, check)
    for _, _, t in sorted(candidates, key=lambda x: (x[0], x[1]))[:max_clips]:
        tasks.append(t)
    return tasks


def license_allowed(license_id: str | None) -> bool:
    return bool(license_id) and license_id.strip().lower() in LICENSE_ALLOWLIST


def _http_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "kinema-clips/1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_license(repo_id: str) -> str | None:
    info = _http_json(f"{HUB}/api/datasets/{repo_id}")
    card = info.get("cardData") or {}
    lic = card.get("license")
    if isinstance(lic, list):
        lic = lic[0] if lic else None
    return lic


def _cam_dir(camera: str) -> str:
    return camera  # Hub video directories are named after the feature key


def cam_safe(camera: str) -> str:
    c = camera.replace("observation.images.", "").replace("observation.", "")
    return _PAGE_SLUG_SAFE.sub("_", c)


def v2_video_url(repo_id: str, revision: str, camera: str, episode: int,
                 chunks_size: int = 1000) -> tuple[str, float]:
    """v2.x layout: one mp4 per episode, grouped chunks_size episodes per
    chunk directory. Seek resolved later via ffprobe."""
    chunk = episode // chunks_size if chunks_size > 0 else 0
    return (f"{HUB}/datasets/{repo_id}/resolve/{revision}/videos/chunk-{chunk:03d}/"
            f"{_cam_dir(camera)}/episode_{episode:06d}.mp4", -1.0)


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "kinema-clips/1"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as w:
        while True:
            b = r.read(1 << 16)
            if not b:
                break
            w.write(b)


def v3_video_url(repo_id: str, revision: str, camera: str, episode: int,
                 tmp: Path) -> tuple[str, float]:
    """v3 layout: episodes are packed into shared mp4 files; meta/episodes maps
    episode_index -> (chunk, file, from_timestamp)."""
    import pyarrow.parquet as pq  # repo dep; imported lazily for offline tests

    meta = (f"{HUB}/datasets/{repo_id}/resolve/{revision}/meta/episodes/"
            f"chunk-000/file-000.parquet")
    pq_path = tmp / "episodes.parquet"
    _download(meta, pq_path)
    t = pq.read_table(pq_path).to_pydict()
    idx = t["episode_index"]
    try:
        row = idx.index(episode)
    except ValueError:
        raise RuntimeError(f"episode {episode} not in meta/episodes")
    ci = t[f"videos/{camera}/chunk_index"][row]
    fi = t[f"videos/{camera}/file_index"][row]
    ts = float(t[f"videos/{camera}/from_timestamp"][row])
    url = (f"{HUB}/datasets/{repo_id}/resolve/{revision}/videos/"
           f"{camera}/chunk-{int(ci):03d}/file-{int(fi):03d}.mp4")
    return url, ts


def fetch_info(repo_id: str, revision: str, tmp: Path) -> dict:
    info_path = tmp / "info.json"
    _download(f"{HUB}/datasets/{repo_id}/resolve/{revision}/meta/info.json", info_path)
    return json.loads(info_path.read_text())


def first_video_camera(info: dict) -> str:
    """First video feature key, for findings that name no camera."""
    for key, feat in (info.get("features") or {}).items():
        if isinstance(feat, dict) and feat.get("dtype") == "video":
            return key
    raise RuntimeError("no video feature declared in meta/info.json")


def probe_duration(url: str) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", url],
        capture_output=True, text=True, timeout=120)
    return float(out.stdout.strip())


def cut_clip(url: str, seek: float, seconds: float, out_path: Path) -> None:
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if seek > 0:
        cmd += ["-ss", f"{seek:.3f}"]
    cmd += ["-i", url, "-t", f"{seconds:.3f}", "-vf", "scale=480:-2",
            "-an", "-c:v", "libx264", "-crf", "30", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
    subprocess.run(cmd, check=True, capture_output=True, timeout=300)


def make_clip(task: ClipTask, license_id: str, out_dir: Path, seconds: float,
              max_clip_mb: int, tmp: Path) -> ClipResult:
    info = fetch_info(task.repo_id, task.revision, tmp)
    camera = task.camera or first_video_camera(info)
    if task.fmt.startswith("v3"):
        url, seek = v3_video_url(task.repo_id, task.revision, camera, task.episode, tmp)
        seek += 0.5  # land inside the episode, past any boundary frame
    else:
        url, seek = v2_video_url(task.repo_id, task.revision, camera, task.episode,
                                 int(info.get("chunks_size") or 1000))
        if seek < 0:
            seek = max(0.0, probe_duration(url) / 2 - seconds / 2)
    name = f"{task.check}-{cam_safe(camera)}-ep{task.episode}.mp4"
    slug_dir = out_dir / task.slug
    slug_dir.mkdir(parents=True, exist_ok=True)
    dest = slug_dir / name
    cut_clip(url, seek, seconds, dest)
    size = dest.stat().st_size
    if size > max_clip_mb * 1024 * 1024:
        dest.unlink()
        raise RuntimeError(f"clip over {max_clip_mb} MB cap ({size} bytes)")
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    return ClipResult(
        file=name, check=task.check, camera=camera, episode=task.episode,
        severity=task.severity, license=license_id, source_url=url,
        source_revision=task.revision, sha256=digest, bytes=size,
        caption=f"{task.check} on {camera}, episode {task.episode}")


def _skip(manifest: dict, repo_id: str, check: str, reason: str) -> None:
    """Record a skip once per (id, check, reason); re-runs must not pile up."""
    entry = {"id": repo_id, "check": check, "reason": reason}
    if entry not in manifest["skipped"]:
        manifest["skipped"].append(entry)


def load_manifest(out_dir: Path) -> dict:
    p = out_dir / "manifest.json"
    if p.is_file():
        return json.loads(p.read_text())
    return {"schema": "kinema-clips/1", "generated": None, "clips": {}, "skipped": []}


def save_manifest(out_dir: Path, m: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "manifest.json"
    tmp = out_dir / ".manifest.json.tmp"
    tmp.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    tmp.replace(p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-json", default="docs/data.json")
    ap.add_argument("--out", default="docs/clips")
    ap.add_argument("--max-clips", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--max-clip-mb", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict to these dataset ids (pilot runs)")
    args = ap.parse_args()

    rows = json.loads(Path(args.data_json).read_text())["datasets"]
    tasks = select_tasks(rows, args.max_clips, set(args.only) if args.only else None)
    out_dir = Path(args.out)
    manifest = load_manifest(out_dir)
    manifest["generated"] = None  # stamped by the caller's VCS, not wall time
    done = failed = 0
    for task in tasks:
        with tempfile.TemporaryDirectory() as td:
            try:
                lic = fetch_license(task.repo_id)
                if not license_allowed(lic):
                    _skip(manifest, task.repo_id, task.check,
                          f"license {lic!r} not on the redistribution allowlist")
                    continue
                res = make_clip(task, lic, out_dir, args.seconds, args.max_clip_mb, Path(td))
                slot = manifest["clips"].setdefault(task.slug, [])
                slot[:] = [c for c in slot
                           if not (c["check"] == res.check and c["camera"] == res.camera
                                   and c["episode"] == res.episode)]
                slot.append(vars(res))
                done += 1
                print(f"clip  {task.repo_id} {res.file} {res.bytes} bytes")
            except Exception as e:  # one bad finding must not stop the pass
                failed += 1
                _skip(manifest, task.repo_id, task.check, f"{type(e).__name__}: {e}")
                print(f"skip  {task.repo_id} {task.check}: {e}", file=sys.stderr)
    save_manifest(out_dir, manifest)
    print(f"{done} clip(s) written, {failed} skipped; manifest at {out_dir}/manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
