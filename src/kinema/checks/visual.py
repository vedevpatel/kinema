"""Check 11 - visual quality (blur / lighting).

HF's RobotData GIGO study put bad visual quality at ~30% of training
loss on Open X-Embodiment.
Optional: needs the `av` extra and --video (videos are big).

Blur is variance-of-Laplacian (no cv2 dependency: a 4-neighbor
convolution done with numpy slicing). Dark frames shrink the Laplacian's
variance, so an episode that is both dark and blurry is attributed to the
lighting (one cause, one report), never double-reported. The Laplacian's
absolute scale
grows with resolution (more pixels inside the same edge), so frames are
decimated with an integer stride down to ~VGA first - striding, not
smoothing, so genuinely sharp edges stay sharp - which keeps one
absolute threshold meaningful across 224p and 4K cameras.
Lighting is the 95th-percentile grayscale on the low side (an
underexposed frame never gets bright anywhere) and the clipped-pixel
fraction on the high side (a burnt-out frame piles up at the brightest
level the codec carries - near 235 in limited-range video, not 255).

Both video layouts are supported: v2.1 keeps one MP4 per episode and
camera; v3.0 packs many episodes into shared MP4s, and meta/episodes
records each episode's [from_timestamp, to_timestamp) segment per camera.
Frames are sampled evenly inside each episode's segment by seeking.
Findings are aggregated per camera - a camera that is blurry in most
episodes is one problem, not fifty.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kinema.checks.base import Check, CheckConfig, CheckResult, Finding, Severity

BLUR_WARN = 30.0  # variance of Laplacian below this reads as blurry
# underexposure: the 95th-percentile brightness (0-255) stays below this.
# Mean brightness misreads dark-but-well-lit scenes (a black sim table with
# bright objects averages ~40 while its highlights reach ~150).
DARK_WARN = 80.0
# overexposure: more than this share of pixels clipped at the codec's
# brightest level (specular highlights and synthetic checkerboards clip
# ~10%; a burnt-out frame clips most of the image)
OVER_WARN = 0.25
_REF_SIZE = (480, 640)  # frames are decimated to at most this before blur
SAMPLES_PER_EPISODE = 10
CAMERA_WARN_SHARE = 0.25  # a camera flagged in >= 25% of sampled episodes
# blank-video. Black: the 99th-percentile pixel stays at the floor (dim real
# scenes measured 27+ on lerobot/droid_100). Frozen: two samples a tenth of an
# episode apart where almost no pixel changed; moving footage on eight real
# datasets changed at least 39 levels at its 99.5th percentile somewhere in
# every episode.
BLACK_P99 = 16.0
FROZEN_DIFF_P995 = 4.0
FROZEN_DIFF_MEAN = 1.0
BLACK_PARTIAL_SAMPLES = 2  # one black sample is a camera warming up
FROZEN_PARTIAL_PAIRS = 4  # consecutive identical pairs: ~40% of the episode
MOVED_FRAC = 0.05  # a state dim moving 5% of its dataset range is motion
# cameras whose frames are legitimately near-black or constant
_NOT_PICTURES = ("depth", "mask", "segm")


@dataclass
class _Segment:
    episode: int
    camera: str
    path: Path
    start: float  # seconds into the file
    end: float | None  # None: to the end of the file (v2.1 per-episode files)


def _decimate(gray: np.ndarray) -> np.ndarray:
    """Integer-stride subsample to at most _REF_SIZE: keeps the absolute
    blur threshold resolution-independent (a larger sensor puts more
    pixels inside the same edge, inflating the raw Laplacian variance)."""
    h, w = gray.shape[:2]
    sy = max(1, -(-h // _REF_SIZE[0]))  # ceil
    sx = max(1, -(-w // _REF_SIZE[1]))
    return gray[::sy, ::sx]


def _saturated_fraction(gray: np.ndarray) -> float:
    """Share of pixels clipped at the brightest level the codec carries.
    Video is usually limited-range (white lands near 235, not 255), so
    "saturated" is relative to the frame's own maximum - with an absolute
    floor so an all-dark frame is not "saturated at 40"."""
    mx = float(gray.max())
    if mx < 200:
        return 0.0
    return float((gray >= mx - 5).mean())


def _clip_mask(gray: np.ndarray) -> np.ndarray:
    """The clipped-pixel mask on a coarse (<= ~64 px) grid, for stability tests."""
    sy = max(1, gray.shape[0] // 64)
    sx = max(1, gray.shape[1] // 64)
    g = gray[::sy, ::sx]
    mx = float(g.max())
    return (g >= mx - 5) if mx >= 200 else np.zeros(g.shape, dtype=bool)


# a clipped region present in this share of a camera's sampled frames is a
# fixed part of the scene (a sim's white canvas, a lamp in shot), not exposure
_STATIC_PERSIST = 0.8
_STATIC_SHARE = 0.8


def _static_clip_share(masks: list[np.ndarray]) -> float:
    """Share of all clipped pixels that sit in the camera's persistent clipped
    region. Near 1: the saturation is static scene content; low: exposure
    that comes and goes with the episodes."""
    shapes = {m.shape for m in masks}
    if len(masks) < 4 or len(shapes) != 1:
        return 0.0
    M = np.stack(masks)
    total = int(M.sum())
    if total == 0:
        return 0.0
    persist = M.mean(axis=0) >= _STATIC_PERSIST
    return float((M & persist).sum()) / total


def _laplacian_variance(gray: np.ndarray) -> float:
    g = gray.astype(np.float64)
    lap = (
        g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    )
    return float(lap.var())


def _segments(ctx) -> list[_Segment]:
    root: Path = ctx.root
    wanted = set(ctx.episode_ids())
    out: list[_Segment] = []
    # v2.1: videos/chunk-*/<camera>/episode_XXXXXX.mp4
    for p in sorted(root.glob("videos/*/*/episode_*.mp4")):
        try:
            ep = int(p.stem.split("_")[-1])
        except ValueError:
            continue
        if ep in wanted:
            out.append(_Segment(ep, p.parent.name, p, 0.0, None))
    if out:
        return out
    # v3.0: shared files, segments recorded in meta/episodes (loaded by the loader)
    template = ctx.info.get("video_path") or ""
    if not template:
        return out
    for ep in sorted(wanted):
        for cam, (chunk, file_idx, start, end) in ctx.video_segments.get(ep, {}).items():
            try:
                rel = template.format(video_key=cam, chunk_index=chunk, file_index=file_idx)
            except (KeyError, IndexError, ValueError):
                continue
            path = root / rel
            if path.exists():
                out.append(_Segment(ep, cam, path, start, end))
    return out


def _sample_file(av, path: Path, segs: list[_Segment]) -> dict[int, list[np.ndarray]]:
    """Grayscale frames sampled evenly inside each segment of one file."""
    frames: dict[int, list[np.ndarray]] = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        duration = None
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        for seg in sorted(segs, key=lambda s: s.start):
            end = seg.end if seg.end is not None else duration
            if end is None:  # unknown length: decode the head sequentially
                got = []
                for i, fr in enumerate(container.decode(stream)):
                    if i % 5 == 0:
                        got.append(fr.to_ndarray(format="gray"))
                    if len(got) >= SAMPLES_PER_EPISODE:
                        break
                frames[seg.episode] = got
                container.seek(0)
                continue
            span = max(end - seg.start, 1e-6)
            targets = [seg.start + (k + 0.5) * span / SAMPLES_PER_EPISODE
                       for k in range(SAMPLES_PER_EPISODE)]
            got = []
            for ts in targets:
                container.seek(int(ts / stream.time_base), stream=stream, backward=True)
                for fr in container.decode(stream):
                    if fr.time is None or fr.time + 1e-6 >= ts:
                        got.append(fr.to_ndarray(format="gray"))
                        break
            frames[seg.episode] = got
    return frames


@dataclass
class _Shot:
    """What the sampled frames of one episode of one camera showed."""

    blur: float
    bright: float
    saturated: float
    black: list[bool]  # per sample
    frozen: list[bool]  # per consecutive pair of samples


@dataclass
class _Scan:
    shots: dict[str, dict[int, _Shot]]
    masks: dict[str, list[np.ndarray]]
    undecodable: list[tuple[str, str, list[int]]]  # (file, error, episodes)


def _same_picture(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return float(d.mean()) < FROZEN_DIFF_MEAN and float(np.percentile(d, 99.5)) <= FROZEN_DIFF_P995


def _scan(av, ctx, segs: list[_Segment]) -> _Scan:
    """Decode the samples once; both video checks read the same result."""
    cached = getattr(ctx, "_video_scan", None)
    if cached is not None:
        return cached
    by_file: dict[Path, list[_Segment]] = {}
    for s in segs:
        by_file.setdefault(s.path, []).append(s)
    scan = _Scan({}, {}, [])
    for path, file_segs in by_file.items():
        cam = file_segs[0].camera
        try:
            sampled = _sample_file(av, path, file_segs)
        except Exception as e:  # noqa: BLE001 - one bad file must not sink the run
            scan.undecodable.append((str(path.relative_to(ctx.root)), f"{type(e).__name__}: {e}",
                                     sorted({s.episode for s in file_segs})))
            continue
        for ep, imgs in sampled.items():
            if imgs:
                scan.shots.setdefault(cam, {})[ep] = _Shot(
                    float(np.median([_laplacian_variance(_decimate(g)) for g in imgs])),
                    float(np.median([np.percentile(g, 95) for g in imgs])),
                    float(np.median([_saturated_fraction(g) for g in imgs])),
                    [bool(np.percentile(g, 99) <= BLACK_P99) for g in imgs],
                    [_same_picture(a, b) for a, b in zip(imgs, imgs[1:])],
                )
                scan.masks.setdefault(cam, []).extend(_clip_mask(g) for g in imgs[:3])
    ctx._video_scan = scan
    return scan


def _longest_run(flags: list[bool]) -> tuple[int, int]:
    """(length, start) of the longest run of True."""
    best, start, run = 0, 0, 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run > best:
            best, start = run, i - run + 1
    return best, start


class _Motion:
    """Did the robot move during part of an episode? None when unknown."""

    def __init__(self, ctx):
        self.values = ctx.state if ctx.state is not None else ctx.action
        self.episode_index = ctx.episode_index
        self.span = None
        if self.values is not None and len(self.values):
            v = np.where(np.isfinite(self.values), self.values, np.nan).reshape(len(self.values), -1)
            self.values = v
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                self.span = np.nanmax(v, axis=0) - np.nanmin(v, axis=0)

    def moved(self, ep: int, lo: float, hi: float) -> bool | None:
        """Motion between fractions lo and hi of the episode."""
        if self.span is None:
            return None
        rows = self.values[self.episode_index == ep]
        rows = rows[int(lo * len(rows)):int(np.ceil(hi * len(rows)))]
        if len(rows) < 2:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            span = np.nanmax(rows, axis=0) - np.nanmin(rows, axis=0)
        return bool(np.any((self.span > 0) & (span > MOVED_FRAC * self.span)))


class BlankVideoCheck(Check):
    id = "blank-video"
    title = "Black or frozen video"
    requires_video = True

    def run(self, ctx, cfg: CheckConfig) -> CheckResult:
        res = CheckResult(self.id, self.title)
        if not cfg.video:
            return self.skip("pass --video to run (downloads MP4s; needs the video extra)")
        try:
            import av
        except ImportError:
            return self.skip("PyAV not installed - pip install the video extra")
        segs = [s for s in _segments(ctx)
                if not any(w in s.camera.lower() for w in _NOT_PICTURES)]
        if not segs:
            return self.skip("no video files found for the loaded episodes")
        scan = _scan(av, ctx, _segments(ctx))
        shots = {c: e for c, e in scan.shots.items()
                 if not any(w in c.lower() for w in _NOT_PICTURES)}
        if not shots:
            return self.skip("no frames could be decoded")
        motion = _Motion(ctx)

        # some files decode, so the decoder works: the others are broken
        for rel, err, broken in scan.undecodable:
            if any(w in rel.lower() for w in _NOT_PICTURES):
                continue
            res.findings.append(Finding(
                self.id, Severity.FAIL, f"{rel}: could not decode ({err})",
                details={"episodes": broken}))

        for cam, eps in sorted(shots.items()):
            black, frozen, still, part_black, part_frozen = [], [], [], [], []
            for ep, shot in sorted(eps.items()):
                n = len(shot.black)
                n_black = sum(shot.black)
                if n_black == n:
                    black.append(ep)
                    continue
                if n_black >= BLACK_PARTIAL_SAMPLES:
                    part_black.append(ep)
                    continue
                run, first = _longest_run(shot.frozen)
                if len(shot.frozen) and run == len(shot.frozen) and n >= SAMPLES_PER_EPISODE // 2:
                    moved = motion.moved(ep, 0.0, 1.0)
                    if moved:
                        frozen.append(ep)
                    elif moved is None:
                        still.append(ep)
                elif run >= FROZEN_PARTIAL_PAIRS:
                    # sample k sits at (k + 0.5) / n of the episode
                    if motion.moved(ep, (first + 0.5) / n, (first + run + 0.5) / n):
                        part_frozen.append(ep)
            total = len(eps)
            # black in every episode is usually an unused camera slot padded
            # with black: worth saying, not proof the recording broke
            padded = total > 1 and len(black) == total
            for kind, bad, sev, what in (
                ("black", black, Severity.WARN if padded else Severity.FAIL,
                 "black for the whole episode"),
                ("frozen", frozen, Severity.FAIL,
                 "frozen for the whole episode while the robot moves"),
                ("part-black", part_black, Severity.WARN, "black for part of the episode"),
                ("part-frozen", part_frozen, Severity.WARN, "frozen for part of the episode"),
                ("still", still, Severity.WARN,
                 "one unchanging picture (no state to tell whether the robot moved)"),
            ):
                if not bad:
                    continue
                msg = f"camera {cam}: {what} in {len(bad)}/{total} episodes (e.g. {bad[:8]})"
                if kind == "black" and padded:
                    msg += " - every episode, so it may be a placeholder camera nobody should train on"
                res.findings.append(Finding(
                    self.id, sev, msg,
                    details={"camera": cam, "kind": kind, "episodes": bad}))
        n_eps = len({ep for e in shots.values() for ep in e})
        res.summary = f"{n_eps} episodes x {len(shots)} camera(s) sampled for black or frozen frames"
        return res


class VisualQualityCheck(Check):
    id = "visual-quality"
    title = "Visual quality (blur, lighting)"
    requires_video = True

    def run(self, ctx, cfg: CheckConfig) -> CheckResult:
        res = CheckResult(self.id, self.title)
        if not cfg.video:
            return self.skip("pass --video to run (downloads MP4s; needs the video extra)")
        try:
            import av
        except ImportError:
            return self.skip("PyAV not installed - pip install the video extra")

        segs = _segments(ctx)
        if not segs:
            return self.skip("no video files found for the loaded episodes")

        scan = _scan(av, ctx, segs)
        # a wholly black episode is blank-video's finding, not a second one here
        blank = {cam: {ep for ep, s in eps.items() if all(s.black)}
                 for cam, eps in scan.shots.items()
                 if not any(w in cam.lower() for w in _NOT_PICTURES)}
        for rel, err, _ in scan.undecodable:
            res.findings.append(Finding(
                self.id, Severity.INFO, f"{rel}: could not decode ({err})"))
        # camera -> episode -> (median blur, median p95 brightness,
        # median saturated-pixel fraction)
        scores = {cam: {ep: (s.blur, s.bright, s.saturated) for ep, s in eps.items()}
                  for cam, eps in scan.shots.items()}
        masks = scan.masks
        if not scores:
            return self.skip("no frames could be decoded")
        n_eps = len({ep for cam in scores.values() for ep in cam})
        for cam, eps in sorted(scores.items()):
            dark = {ep: g for ep, (_, g, _) in eps.items()
                    if g < DARK_WARN and ep not in blank.get(cam, ())}
            over = {ep: f for ep, (_, _, f) in eps.items() if f > OVER_WARN}
            # darkness shrinks the Laplacian's variance, so a dark episode
            # reads as blurry with no defocus involved: episodes that are both
            # are attributed to the lighting, not to blur - one cause, one
            # report (fix the exposure, then re-measure the focus)
            raw_blur = {ep: b for ep, (b, _, _) in eps.items()
                        if b < BLUR_WARN and ep not in blank.get(cam, ())}
            blur = {ep: b for ep, b in raw_blur.items() if ep not in dark}
            n_confounded = len(raw_blur) - len(blur)
            for kind, bad, thresh, unit, worst_high in (
                ("blurry", blur, BLUR_WARN, "blur score", False),
                ("underexposed", dark, DARK_WARN, "95th-percentile brightness", False),
                ("overexposed", over, OVER_WARN, "saturated-pixel fraction", True),
            ):
                if not bad:
                    continue
                share = len(bad) / len(eps)
                worst = sorted(bad, key=lambda ep: bad[ep], reverse=worst_high)[:8]
                op = ">" if worst_high else "<"
                sev = Severity.WARN if share >= CAMERA_WARN_SHARE else Severity.INFO
                msg = (f"camera {cam}: {kind} in {len(bad)}/{len(eps)} episodes "
                       f"({unit} {op} {thresh:g}; worst {worst})")
                details: dict = {"camera": cam, "kind": kind, "episodes": sorted(bad),
                                 "values": {str(e): v for e, v in bad.items()}}
                if kind == "overexposed":
                    static = _static_clip_share(masks.get(cam, []))
                    details["static_clip_share"] = static
                    if static >= _STATIC_SHARE:
                        # the same pixels clip in nearly every frame: a white sim
                        # canvas or a fixed light in shot - scene content, not
                        # exposure the policy loses detail to
                        sev = Severity.INFO
                        msg += (f"; {static:.0%} of the clipped pixels are the same fixed "
                                "region in every frame - a static saturated background "
                                "(sim canvas, fixed light), not an exposure problem")
                if kind == "underexposed" and n_confounded:
                    msg += (f"; {n_confounded} dark episode(s) also read as blurry - "
                            "counted once, here: dark frames shrink the blur metric")
                    details["confounded_blur"] = n_confounded
                res.findings.append(Finding(self.id, sev, msg, details=details))
        med = {cam: float(np.median([b for b, _, _ in eps.values()])) for cam, eps in scores.items()}
        res.details = {"median_blur_per_camera": med,
                       "median_p95_brightness_per_camera": {
                           cam: float(np.median([g for _, g, _ in eps.values()]))
                           for cam, eps in scores.items()},
                       "median_saturated_fraction_per_camera": {
                           cam: float(np.median([f for _, _, f in eps.values()]))
                           for cam, eps in scores.items()}}
        res.summary = (
            f"{n_eps} episodes x {len(scores)} camera(s) sampled; median blur "
            + ", ".join(f"{c} {v:.0f}" for c, v in sorted(med.items()))
        )
        return res
