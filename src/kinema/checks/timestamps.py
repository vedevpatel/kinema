"""Checks 2 & 3 - timestamp grid and dropped frames.

Hand-rolled dataset conversions routinely produce timestamps that sit
off the 1/fps grid, non-monotonic runs, and frame_index gaps. Their
effect on temporal windows and video access depends on the loader and
the source video timeline.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from kinema.checks.base import Check, CheckConfig, CheckResult, Finding, Severity
from kinema.checks.visual import _segments


_LEROBOT_TOLERANCE_S = 1e-4  # LeRobotDataset's default tolerance_s

# What row spacing does and does not decide, per the assurance runs
# (loader-verification/, shifted-queries/, torchcodec-backend/ 2026-11-22):
# LeRobot 0.3.3 validates spacing against tolerance_s at construction
# (check_timestamps_sync); 0.4.0 and 0.5.1 do not call it. Video lookup
# compares each query with the video's own frame timestamps, so spacing in
# the frame table alone does not decide it: an episode 67% off its grid
# decoded at every tested query with both pyav and torchcodec.
_SPACING_SCOPE = (
    "LeRobot 0.3.3 rejects spacing beyond tolerance_s (1e-4 s) when the dataset is "
    "built (check_timestamps_sync); 0.4.0 and 0.5.1 do not check spacing, and video "
    "lookup depends on the video's own frame timestamps, which this check does not read"
)


# a catalogued episode counts as running at a measured rate when its rows,
# spread over its video segment, come within this fraction of that rate
_RATE_MATCH_FRAC = 0.05


def _catalogued_at_rate(ctx, rate: float) -> list[int]:
    """Every catalogued episode whose video segments, on all cameras, last as
    long as its rows would at ``rate`` Hz. Metadata only, so it covers the
    episodes a sampled audit never loaded. On its own this cannot tell a
    wrong rate from a short video, so call it only for a rate that the row
    timestamps of a loaded episode have shown."""
    out = []
    segments = getattr(ctx, "video_segments", None) or {}
    for ep, length in (getattr(ctx, "catalogue_lengths", None) or {}).items():
        cams = segments.get(ep)
        if cams and all(t1 > t0 and abs(length / (t1 - t0) / rate - 1.0) <= _RATE_MATCH_FRAC
                        for _, _, t0, t1 in cams.values()):
            out.append(int(ep))
    return sorted(out)


def _off_rate_finding(ctx, check_id: str, off: list[tuple[int, float]]) -> Finding:
    """One WARN for the loaded episodes stamped evenly at another rate."""
    fps = ctx.fps
    groups: dict[int, list[tuple[int, float]]] = {}
    for ep, rate in off:
        groups.setdefault(round(rate), []).append((ep, rate))
    parts, catalogued = [], {}
    for hz, seen in sorted(groups.items(), key=lambda g: -len(g[1])):
        eps = [e for e, _ in seen]
        ex = ", ".join(str(e) for e in eps[:5])
        part = (f"{len(eps)} of the loaded episode(s) recorded at about {hz} Hz "
                f"(episode(s) {ex}{', ...' if len(eps) > 5 else ''}), so a 1 s window "
                f"there covers {fps / float(np.median([r for _, r in seen])):.2f} s")
        matches = _catalogued_at_rate(ctx, float(np.median([r for _, r in seen])))
        if len(matches) > len(eps):
            part += (f"; {len(matches)} of {len(ctx.catalogue_lengths)} episodes in the "
                     f"metadata have video segments that fit {hz} Hz (rows of the unloaded "
                     "ones were not read)")
            catalogued[str(hz)] = matches
        parts.append(part)
    return Finding(
        check_id, Severity.WARN,
        f"declared {fps:g} fps is wrong for some episodes: " + ". ".join(parts)
        + ". LeRobot turns delta_timestamps into row offsets with the declared fps, so "
          "training mixes time steps. Fix: resample those episodes (rows and video) to "
          f"{fps:g} fps, or move them to their own dataset. " + _SPACING_SCOPE,
        details={"episodes": [e for e, _ in off], "declared_fps": fps,
                 "rates_hz": sorted(groups), "catalogue_episodes": catalogued},
    )


class TimestampGridCheck(Check):
    id = "timestamp-grid"
    title = "Timestamp grid (spacing, monotonic, start at 0)"

    # Measured on frame-to-frame spacing, not distance from an absolute
    # grid: a constant offset leaves spacing intact, while any jitter makes
    # the absolute distance saturate at half a period and say nothing.
    # LeRobot looks video frames up by timestamp. A nonzero start decoded in
    # the assurance runs whenever the video timeline covered those timestamps
    # (droid: rows from 0.733 s, video from 0 s), so the offset alone is a
    # WARN: it says nothing about whether frames and rows show the same
    # instant. A FAIL needs demonstrated loss: missing timestamps, an order
    # violation, or distinct timestamps that become equal or decreasing in the
    # float32 that LeRobot 0.3.3, 0.4.0 and 0.5.1 convert them to when loading
    # (hf_transform_to_torch).
    # Coarse float32 resolution alone is reported as a risk, not a FAIL.

    def run(self, ctx, cfg: CheckConfig) -> CheckResult:
        res = CheckResult(self.id, self.title)
        if ctx.present_columns is not None and "timestamp" not in ctx.present_columns:
            # a required LeRobot feature: delta_timestamps windows and video
            # frame lookup both read it, so the dataset does not load for
            # training. One dataset-level finding, not invented per-episode ones.
            res.findings.append(Finding(
                self.id, Severity.FAIL,
                "timestamp column missing from the frame data - LeRobot needs it for "
                "delta_timestamps windows and video frame lookup; the time grid "
                "cannot be verified"))
            res.summary = "timestamp column missing"
            return res
        if not ctx.fps:
            return self.skip("fps missing from meta/info.json")
        fps = ctx.fps
        period = 1.0 / fps
        has_video = any(
            isinstance(v, dict) and v.get("dtype") == "video"
            for v in (ctx.info.get("features") or {}).values()
        )
        worst_jit, worst_ep = 0.0, None
        nonmono_eps = 0
        loose_eps: list[tuple[int, float]] = []
        flagged: set[int] = set()
        offset_eps: list[tuple[int, float, float]] = []  # (episode, start, max |t|)
        jitter_eps: list[tuple[int, float, int]] = []  # (episode, jitter, gaps)
        off_rate: list[tuple[int, float]] = []  # (episode, Hz): even, wrong rate
        collapse_eps: list[tuple[int, int, int]] = []  # (episode, lost pairs, rows)
        for ep in ctx.episode_ids():
            rows = ctx.rows_for(ep)
            if len(rows) < 3:
                continue
            t = ctx.timestamp[rows]
            d = np.diff(t)
            nonmono = int((d <= 0).sum())
            if nonmono:
                nonmono_eps += 1
                flagged.add(ep)
                res.findings.append(
                    Finding(
                        self.id,
                        Severity.FAIL,
                        f"episode {ep}: {nonmono} non-monotonic timestamp(s) "
                        "(equal or decreasing) - temporal window sampling breaks here",
                        episode_index=ep,
                    )
                )
                continue
            # LeRobot holds timestamps as float32 (hf_transform_to_torch).
            # Count consecutive pairs, strictly increasing as stored, that
            # stop increasing after that conversion: demonstrated loss, not
            # a magnitude cutoff.
            lost = int((np.diff(t.astype(np.float32)) <= 0).sum())
            if lost:
                flagged.add(ep)
                collapse_eps.append((ep, lost, len(t)))
            if abs(t[0]) > 0.5 * period:
                offset_eps.append((ep, float(t[0]), float(np.abs(t).max())))
            jit = float(np.abs(d - period).max()) * fps  # fraction of a period
            gaps = int((d > 1.5 * period).sum())
            if jit > worst_jit:
                worst_jit, worst_ep = jit, ep
            step = float(np.median(d))
            if (abs(step * fps - 1.0) > cfg.grid_warn_frac
                    and float(np.abs(d - step).max()) <= cfg.grid_warn_frac * step):
                # evenly spaced, at another rate: a wrong fps, not jitter or
                # dropped frames
                flagged.add(ep)
                off_rate.append((ep, 1.0 / step))
            elif jit > cfg.grid_warn_frac:
                flagged.add(ep)
                jitter_eps.append((ep, jit, gaps))
            elif jit * period > _LEROBOT_TOLERANCE_S:
                # below the WARN line (small, routine jitter) but above what
                # LeRobot accepts by default: worth knowing before training
                loose_eps.append((ep, jit))
        if off_rate:
            res.findings.append(_off_rate_finding(ctx, self.id, off_rate))
        if loose_eps and not jitter_eps:
            worst_l = max(j for _, j in loose_eps)
            res.findings.append(Finding(
                self.id, Severity.INFO,
                f"{len(loose_eps)} episode(s) with frame-spacing jitter up to "
                f"{worst_l * period * 1000:.2f} ms ({worst_l:.1%} of a period): under the "
                f"{cfg.grid_warn_frac:.0%} WARN line. LeRobot 0.3.3's construction check "
                f"(check_timestamps_sync) needs tolerance_s >= {worst_l * period:.4f} "
                f"for this spacing (default {_LEROBOT_TOLERANCE_S:g} s); 0.4.0 and 0.5.1 do "
                "not check spacing",
                details={"episodes": [e for e, _ in loose_eps]},
            ))
        if jitter_eps:
            # one finding for the whole grid problem, not one per episode:
            # the fix is a re-stamped timeline for the dataset, and a long
            # run of per-episode WARNs buries every other finding
            worst_j = max(j for _, j, _ in jitter_eps)
            gaps_total = sum(g for _, _, g in jitter_eps)
            ex = ", ".join(str(e) for e, _, _ in jitter_eps[:8])
            res.findings.append(
                Finding(
                    self.id,
                    Severity.WARN,
                    f"{len(jitter_eps)} episode(s) off the {fps:g} fps grid "
                    f"(episodes {ex}{', ...' if len(jitter_eps) > 8 else ''}): "
                    f"frame spacing deviates up to {worst_j:.0%} of a period"
                    + (f", {gaps_total} dropped-frame gap(s) in total" if gaps_total else "")
                    + f" ({worst_j * period:.4f} s). LeRobot takes temporal windows in rows, "
                    "so windows across these deviations can span a different time than the "
                    "policy config intends. " + _SPACING_SCOPE,
                    details={"episodes": [e for e, _, _ in jitter_eps],
                             "jitter_fraction": worst_j, "gaps": gaps_total},
                )
            )
        if collapse_eps:
            lost_total = sum(n for _, n, _ in collapse_eps)
            ex = ", ".join(f"{e} ({n}/{r - 1})" for e, n, r in collapse_eps[:5])
            res.findings.append(Finding(
                self.id, Severity.FAIL,
                f"{len(collapse_eps)} episode(s) whose distinct timestamps collapse in float32 "
                f"(LeRobot 0.3.3-0.5.1 load timestamps as float32): {lost_total} consecutive "
                f"pair(s) become equal or decreasing (episode (pairs/total): {ex}"
                f"{', ...' if len(collapse_eps) > 5 else ''}) - those rows lose their own time"
                + ("; video lookups query one value for several rows" if has_video else "")
                + "; LeRobot 0.3.3's construction check (check_timestamps_sync) rejects the "
                "resulting spacing",
                details={"episodes": [e for e, _, _ in collapse_eps], "pairs_lost": lost_total},
            ))
        if offset_eps:
            ex = ", ".join(f"{e} ({t0:.4g}s)" for e, t0, _ in offset_eps[:5])
            resolution = float(np.spacing(np.float32(max(m for _, _, m in offset_eps))))
            risk = (
                f"; risk: at this magnitude float32 (LeRobot's timestamp dtype) resolves "
                f"only {resolution:.3g} s, coarser than tolerance_s (1e-4 s)"
                if resolution > _LEROBOT_TOLERANCE_S else ""
            )
            res.findings.append(
                Finding(
                    self.id,
                    Severity.WARN if has_video else Severity.INFO,
                    f"{len(offset_eps)} episode(s) whose timestamps do not start at 0: {ex}"
                    + (" - LeRobot looks video frames up by these timestamps; lookup succeeds "
                       "when the video timeline covers them (not read by this check), and "
                       "timestamps alone cannot show whether frames and rows are aligned in time"
                       if has_video else " - harmless without videos (spacing is what matters)")
                    + risk,
                    details={"episodes": [e for e, _, _ in offset_eps],
                             "float32_resolution_s": resolution},
                )
            )
        if not any(f.severity >= Severity.WARN for f in res.findings):
            res.summary = (f"evenly spaced at {fps:g} fps and monotonic" if not loose_eps else
                           f"monotonic, within the WARN line at {fps:g} fps; jitter exceeds "
                           f"LeRobot's default tolerance_s in {len(loose_eps)} episode(s)")
        else:
            # the spacing figure only when spacing is a problem: otherwise it
            # read "0% of a period (episode 0)" for a fault in another episode
            spacing = (f"; worst spacing deviation {worst_jit:.0%} of a period (episode {worst_ep})"
                       if jitter_eps or off_rate else "")
            res.summary = (
                f"{len(flagged)}/{ctx.total_episodes} episodes flagged"
                + spacing
                + (f"; {nonmono_eps} with timestamps that repeat or go backwards" if nonmono_eps else "")
                + (f"; {len(off_rate)} at another rate than {fps:g} fps" if off_rate else "")
                + (f"; {len(offset_eps)} not starting at 0" if offset_eps else "")
                + (f"; {len(collapse_eps)} collapsing in float32" if collapse_eps else "")
            )
        return res


def _segment_matches_rows(ctx, ep: int, seg_s: float, min_dev: float) -> float | None:
    """The row rate (Hz), when the episode's own timestamps run at a rate
    other than the declared fps AND the video segment lasts as long as they
    do. Then duration x declared fps is not the video's frame count, and
    comparing it with the row count says nothing about missing frames."""
    t = ctx.timestamp[ctx.rows_for(ep)]
    if len(t) < 3:
        return None
    d = np.diff(t)
    if not np.all(np.isfinite(d)) or np.any(d <= 0):
        return None
    step = float(np.median(d))
    if abs(step * ctx.fps - 1.0) <= min_dev:  # timestamp-grid stays quiet here
        return None
    if abs(seg_s - (float(t[-1] - t[0]) + step)) > max(3 * step, 1.0 / ctx.fps):
        return None
    return 1.0 / step


def _past_segment_end(ctx, cam: str, eps: list) -> str:
    """What a LeRobot lookup does for the rows past a too-short segment.

    The loader adds the row's time to the episode's from_timestamp and reads
    the shared MP4 there, without stopping at to_timestamp. When another
    episode starts at that point, its frame is exactly where the loader asks,
    so it is returned with no error. When none does (end of file), the lookup
    raises. Reproduced in loader-verification/2026-12-26-short-segments."""
    starts = {(c, chunk, file, round(t0 * ctx.fps))
              for per_cam in ctx.video_segments.values()
              for c, (chunk, file, t0, _) in per_cam.items()}
    followed = 0
    for ep in eps:
        chunk, file, _, t1 = ctx.video_segments[ep][cam]
        followed += (cam, chunk, file, round(t1 * ctx.fps)) in starts
    if followed == len(eps):
        return ("for the rows past the segment end LeRobot returns the next "
                "episode's frames, with no error")
    if not followed:
        return ("no episode follows in the same file, so loading the rows past "
                "the segment end fails")
    return (f"for the rows past the segment end LeRobot returns the next episode's "
            f"frames with no error ({followed} of {len(eps)} episodes); where no "
            f"episode follows in the file, loading them fails ({len(eps) - followed})")


def _frames_missing(ctx, ep: int, n_vid: int, seg_s: float) -> bool:
    """Whether a segment of n_vid frames lasting seg_s seconds leaves a row of
    the episode without a frame of its own.

    Two or more frames short always counts. One frame short counts when the
    last row's timestamp lands at or past the segment end, which is where the
    loader then reads the next episode's first frame. Rows stamped slightly
    faster than the declared fps can round to one frame "short" while every
    lookup still lands inside the segment."""
    rows = ctx.rows_for(ep)
    if n_vid >= len(rows):
        return False
    if n_vid < len(rows) - 1:
        return True
    last = float(ctx.timestamp[rows[-1]])
    return not (np.isfinite(last) and last < seg_s - 0.5 / ctx.fps)


def _segment_is_short(ctx, ep: int, cam: str) -> bool:
    seg = (ctx.video_segments or {}).get(ep, {}).get(cam)
    if seg is None or not ctx.fps:
        return False
    return _frames_missing(ctx, ep, int(round((seg[3] - seg[2]) * ctx.fps)), seg[3] - seg[2])


def count_video_frames(ctx) -> tuple[dict, list]:
    """({(episode, camera): frames}, [(file, why)]) for the MP4s on disk.

    Frames are counted from packet timestamps (no decoding). A shared v3 file
    is split by each episode's [from, to) segment. Files that are not present
    are left out: absence is the pointer checks' job."""
    counted: dict = {}
    broken: list = []
    if getattr(ctx, "root", None) is None:
        return counted, broken
    av: Any = None
    try:
        import av as _av
        av = _av
    except ImportError:
        pass
    by_file: dict = {}
    for seg in _segments(ctx):
        by_file.setdefault(seg.path, []).append(seg)
    for path, segs in by_file.items():
        name = path.relative_to(ctx.root).as_posix()
        if path.stat().st_size == 0:
            broken.append((name, "empty file"))
            continue
        if av is None:
            continue
        try:
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                rate = float(stream.average_rate or ctx.fps or 30.0)
                times = np.sort(np.asarray(
                    [float(p.pts * p.time_base) for p in container.demux(stream)
                     if p.pts is not None and p.size]))
        except Exception as e:  # noqa: BLE001 - any unreadable video is the finding
            broken.append((name, type(e).__name__))
            continue
        if not len(times):
            broken.append((name, "no video frames"))
            continue
        half = 0.5 / rate
        for seg in segs:
            if seg.end is None:
                n = len(times)
            else:
                lo, hi = np.searchsorted(times, [seg.start - half, seg.end - half])
                n = int(hi - lo)
            counted[(seg.episode, seg.camera)] = n
    return counted, broken


class DroppedFramesCheck(Check):
    id = "dropped-frames"
    title = "Dropped / duplicated frames"

    def run(self, ctx, cfg: CheckConfig) -> CheckResult:
        res = CheckResult(self.id, self.title)
        n_gap = n_meta_mismatch = n_dup = 0
        has_frame_index = ctx.present_columns is None or "frame_index" in ctx.present_columns
        if not has_frame_index:
            res.findings.append(Finding(
                self.id, Severity.WARN,
                "frame_index column missing from the frame data - a default LeRobot "
                "feature; gap/duplicate-index checks not "
                "evaluated (metadata length and video evidence are still checked)"))
        for col in ("frame_index", "timestamp", "episode_index"):
            k = (ctx.null_counts or {}).get(col)
            if k:
                res.findings.append(Finding(
                    self.id, Severity.WARN,
                    f"{k} null value(s) in the {col} column - filled so the rest of the "
                    "audit could run, but loaders that read the column will choke on them",
                    details={"column": col, "nulls": int(k)}))
        if ctx.unreadable_files:
            ex = "; ".join(f"{name} ({err})" for name, err in ctx.unreadable_files[:3])
            res.findings.append(
                Finding(
                    self.id,
                    Severity.FAIL,
                    f"{len(ctx.unreadable_files)} data file(s) cannot be read: {ex} - "
                    "loading this dataset will crash; their episodes were not audited",
                    details={"files": [n for n, _ in ctx.unreadable_files]},
                )
            )
        if ctx.duplicate_episode_ids:
            dup = ctx.duplicate_episode_ids
            ex = ", ".join(f"{e} (x{n})" for e, n in list(dup.items())[:8])
            res.findings.append(
                Finding(
                    self.id,
                    Severity.FAIL,
                    f"{len(dup)} episode index(es) catalogued more than once in the metadata: "
                    f"{ex}{'...' if len(dup) > 8 else ''} - typical of merged recording sessions "
                    "that each restarted at 0; frames of different episodes share one index",
                    details={"duplicates": {str(k): v for k, v in dup.items()}},
                )
            )
        by_pos = getattr(ctx, "episode_ids_by_position", None)
        if by_pos:
            res.findings.append(Finding(
                self.id, Severity.WARN,
                f"meta/episodes catalogues episode_index {by_pos[0]}..{by_pos[-1]} but the frames "
                f"number episodes 0..{len(by_pos) - 1}: matched by position to audit them. "
                "LeRobot's default positional lookup trains on this, but selecting episodes "
                "by index (episodes=[...]) and any tool keyed on episode_index disagree - "
                "rewrite one side so they match",
                details={"kind": "positional-episode-index",
                         "catalogue": [by_pos[0], by_pos[-1]], "frames": [0, len(by_pos) - 1]},
            ))
        for ep in ctx.episode_ids():
            rows = ctx.rows_for(ep)
            fi = ctx.frame_index[rows]
            meta = ctx.meta_for(ep)
            if has_frame_index and len(fi) > 1:
                gaps = int((np.diff(fi) > 1).sum())
                dups = int((np.diff(fi) == 0).sum())
            else:
                gaps = dups = 0
            if gaps:
                n_gap += 1
                res.findings.append(
                    Finding(
                        self.id,
                        Severity.WARN,
                        f"episode {ep}: {gaps} gap(s) in frame_index - dropped frames",
                        episode_index=ep,
                    )
                )
            if dups:
                n_dup += 1
                res.findings.append(
                    Finding(
                        self.id,
                        Severity.WARN,
                        f"episode {ep}: {dups} duplicated frame_index value(s)",
                        episode_index=ep,
                    )
                )
            if meta is not None and meta.length and meta.length != len(rows):
                n_meta_mismatch += 1
                res.findings.append(
                    Finding(
                        self.id,
                        Severity.FAIL,
                        f"episode {ep}: metadata says {meta.length} frames but the data "
                        f"holds {len(rows)} rows - episode metadata disagrees with the data",
                        episode_index=ep,
                        details={"meta_length": meta.length, "rows": int(len(rows))},
                    )
                )
        # video segment length vs frames in the data, from metadata alone
        # (v3 records every episode's [from, to) per camera). A segment
        # shorter than the data leaves rows that point past its end.
        n_vid_bad = 0
        off_fps: dict[str, list] = {}
        # frames actually in the MP4s on disk (none when videos were not fetched)
        counted, broken = count_video_frames(ctx)
        if broken:
            n_vid_bad += len(broken)
            ex = "; ".join(f"{p} ({why})" for p, why in broken[:3])
            res.findings.append(Finding(
                self.id, Severity.FAIL,
                f"{len(broken)} video file(s) cannot be read: {ex} - loading their frames will fail",
                details={"files": [p for p, _ in broken]}))
        short_counted: dict[str, list] = {}
        for (ep, cam), n_vid in sorted(counted.items()):
            n_rows = len(ctx.rows_for(ep))
            missing = (_frames_missing(ctx, ep, n_vid, n_vid / ctx.fps) if ctx.fps
                       else n_vid < n_rows)
            if missing:
                short_counted.setdefault(cam, []).append((ep, n_vid, n_rows))
        for cam, bad in short_counted.items():
            n_vid_bad += len(bad)
            ep, nv, nr = bad[0]
            eps = [b[0] for b in bad]
            consequence = "some rows have no frame of their own"
            if all(_segment_is_short(ctx, e, cam) for e in eps):
                consequence += "; " + _past_segment_end(ctx, cam, eps)
            res.findings.append(Finding(
                self.id, Severity.FAIL,
                f"camera {cam}: {len(bad)} episode(s) with fewer video frames than rows, counted "
                f"in the file (e.g. episode {ep}: {nv} video frames, {nr} rows) - {consequence}",
                details={"camera": cam, "episodes": [b[0] for b in bad], "counted": True}))
        if ctx.video_segments and ctx.fps:
            short: dict[str, list] = {}
            long_: dict[str, list] = {}
            for ep in ctx.episode_ids():
                n_rows = len(ctx.rows_for(ep))
                for cam, (_, _, t0, t1) in ctx.video_segments.get(ep, {}).items():
                    n_vid = int(round((t1 - t0) * ctx.fps))
                    n_real = counted.get((ep, cam))
                    if n_real is not None:
                        # short is settled by the count above; "long" needs both
                        # a longer segment and more frames than rows
                        if n_vid > n_rows + 1 and n_real > n_rows + 1:
                            long_.setdefault(cam, []).append((ep, n_real, n_rows))
                        continue
                    if n_vid < n_rows or n_vid > n_rows + 1:
                        rate = _segment_matches_rows(ctx, ep, t1 - t0, cfg.grid_warn_frac)
                        if rate is not None:
                            off_fps.setdefault(cam, []).append((ep, rate))
                            continue
                    if _frames_missing(ctx, ep, n_vid, t1 - t0):
                        short.setdefault(cam, []).append((ep, n_vid, n_rows))
                    elif n_vid > n_rows + 1:
                        long_.setdefault(cam, []).append((ep, n_vid, n_rows))
            for cam, bad in short.items():
                n_vid_bad += len(bad)
                ep, nv, nr = bad[0]
                res.findings.append(Finding(
                    self.id, Severity.FAIL,
                    f"camera {cam}: {len(bad)} episode(s) whose video segment is shorter than "
                    f"the data (e.g. episode {ep}: {nv} video frames, {nr} rows) - "
                    f"{_past_segment_end(ctx, cam, [b[0] for b in bad])}",
                    details={"camera": cam, "episodes": [b[0] for b in bad]},
                ))
            for cam, bad in long_.items():
                n_vid_bad += len(bad)
                ep, nv, nr = bad[0]
                res.findings.append(Finding(
                    self.id, Severity.WARN,
                    f"camera {cam}: {len(bad)} episode(s) whose video segment is longer than "
                    f"the data (e.g. episode {ep}: {nv} video frames, {nr} rows) - images and "
                    "states may be misaligned",
                    details={"camera": cam, "episodes": [b[0] for b in bad]},
                ))
            for cam, seen in off_fps.items():
                ep, rate = seen[0]
                res.findings.append(Finding(
                    self.id, Severity.INFO,
                    f"camera {cam}: {len(seen)} episode(s) whose rows are stamped at a different "
                    f"rate than the declared {ctx.fps:g} fps (e.g. episode {ep}: about {rate:.0f} Hz) "
                    "while the video segment spans the same time as the rows - the segment is not "
                    "short or long on this evidence; video frames were not counted",
                    details={"camera": cam, "episodes": [s[0] for s in seen]},
                ))
        elif not ctx.video_segments:
            res.findings.append(Finding(
                self.id, Severity.INFO,
                "no per-episode video segments in the metadata (v2.x or no videos): "
                "video frame counts not cross-checked",
            ))
        if n_gap == n_meta_mismatch == n_dup == n_vid_bad == 0 and not ctx.duplicate_episode_ids \
                and not ctx.unreadable_files and not by_pos:
            res.summary = ("frame_index contiguous; episode lengths" if has_frame_index
                           else "frame_index unavailable; episode lengths") + (
                (" and video segment durations" if off_fps else " and video segments")
                if ctx.video_segments else "") + " match the data"
        else:
            # name every problem the findings report, not only the three
            # per-episode counters (a video-only FAIL read "0 gaps, 0 dup")
            parts = [x for x in (
                f"{n_gap} episode(s) with gaps" if n_gap else "",
                f"{n_dup} with duplicate indices" if n_dup else "",
                f"{n_meta_mismatch} with metadata length mismatches" if n_meta_mismatch else "",
                f"{n_vid_bad} video segment mismatch(es)" if n_vid_bad else "",
                f"{len(ctx.unreadable_files)} unreadable data file(s)" if ctx.unreadable_files else "",
                f"{len(ctx.duplicate_episode_ids)} episode index(es) catalogued twice"
                if ctx.duplicate_episode_ids else "",
                "metadata and frames number episodes differently (matched by position)"
                if by_pos else "",
            ) if x]
            res.summary = "; ".join(parts) or "frame bookkeeping findings (see below)"
        return res
