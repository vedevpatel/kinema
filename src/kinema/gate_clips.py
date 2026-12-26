"""Evidence clips for `kinema gate --clips-dir`.

For a LOCAL dataset with camera video, cut a few-second clip of the flagged
episode for each FAIL/WARN video-evidence finding, so a reviewer sees the
problem instead of reading a number. Clips are written to a directory (the
GitHub Action uploads it as a workflow artifact). Nothing is fetched: Hub
sources are skipped, since a clip republishes a slice of someone's data.
Needs ffmpeg on PATH; without it, no clips are written and the gate is
unaffected.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from kinema.checks.base import Severity

CLIP_CHECKS = {"blank-video", "visual-quality", "stuck-actuator", "camera-coverage"}
CLIP_SECONDS = 4.0
MAX_CLIPS = 6


def _video_path(root: Path, info: dict, cam: str, ep: int, chunk: int, file_idx: int) -> Path | None:
    template = info.get("video_path")
    if not template:
        return None
    size = int(info.get("chunks_size") or 1000)
    try:
        rel = template.format(video_key=cam, episode_index=ep, episode_chunk=ep // size,
                              chunk_index=chunk, file_index=file_idx)
    except (KeyError, IndexError, ValueError):
        return None
    p = root / rel
    return p if p.is_file() else None


def _first_camera(info: dict) -> str | None:
    for key, feat in (info.get("features") or {}).items():
        if isinstance(feat, dict) and feat.get("dtype") == "video":
            return key
    return None


def _duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(path)],
                         capture_output=True, text=True, timeout=120)
    return float(out.stdout.strip())


def write_gate_clips(ctx, report, out_dir: Path, seconds: float = CLIP_SECONDS,
                     max_clips: int = MAX_CLIPS) -> list[dict]:
    """Cut clips for serious video-evidence findings. Returns one dict per clip
    ({file, check, severity, camera, episode, message}); [] when nothing applies."""
    if ctx.repo_id is not None or not shutil.which("ffmpeg"):
        return []
    info = ctx.info or {}
    clips: list[dict] = []
    seen: set[str] = set()
    findings = []
    for r in report.results:
        if r.check_id not in CLIP_CHECKS:
            continue
        for f in r.findings:
            if f.severity in (Severity.FAIL, Severity.WARN):
                findings.append((0 if f.severity == Severity.FAIL else 1, f))
    for _, f in sorted(findings, key=lambda x: x[0]):
        if len(clips) >= max_clips:
            break
        if f.check_id in seen:
            continue  # one clip per check
        eps = []
        for e in (f.details or {}).get("episodes") or []:
            try:
                eps.append(int(e))
            except (TypeError, ValueError):
                pass
        if not eps:
            continue
        ep = sorted(eps)[0]
        cam = (f.details or {}).get("camera") or _first_camera(info)
        if not cam:
            continue
        seg = ctx.video_segments.get(ep, {}).get(cam)
        try:
            if seg:  # v3: episodes packed into shared files
                chunk, file_idx, start, _ = seg
                src = _video_path(ctx.root, info, cam, ep, chunk, file_idx)
                seek = start + 0.5
            else:  # v2: one file per episode, clip from the middle
                size = int(info.get("chunks_size") or 1000)
                src = _video_path(ctx.root, info, cam, ep, ep // size, ep)
                seek = max(0.0, _duration(src) / 2 - seconds / 2) if src else 0.0
            if src is None:
                continue
            safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in cam.replace("observation.images.", ""))
            name = f"{f.check_id}-{safe}-ep{ep}.mp4"
            out_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{seek:.3f}", "-i", str(src),
                            "-t", f"{seconds:.3f}", "-vf", "scale=480:-2", "-an", "-c:v", "libx264",
                            "-crf", "30", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(out_dir / name)],
                           check=True, capture_output=True, timeout=300)
        except (OSError, ValueError, subprocess.SubprocessError):
            continue  # a clip that cannot be cut never fails the gate
        seen.add(f.check_id)
        clips.append({"file": name, "check": f.check_id, "severity": f.severity.name,
                      "camera": cam, "episode": ep, "message": f.message})
    return clips
