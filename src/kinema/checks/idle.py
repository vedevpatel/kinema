"""Checks 5 & 6 - idle segments and stuck actuators.

Idle stretches teach the policy to do nothing (the classic "robot stays
still at inference" postmortem). A joint that never moves may be a broken
actuator, a disabled motor, or a recording bug - and the policy can learn
to ignore that joint. An individual quaternion component is not a joint.
"""

from __future__ import annotations

import re

import numpy as np

from kinema.checks.base import Check, CheckConfig, CheckResult, Finding, Severity
from kinema.stats import (action_gripper_dims, canonical, is_generic, structural_velocity_dims,
                          toggle_dims, velocity_dims)

_PICK_WORDS = ("pick", "place", "grasp", "grab", "lift")
_QUAT_COMPONENT = re.compile(r"^(?P<stem>.*(?:^|[._-])(?:quat|quaternion))[._-](?P<axis>[xyzw])$")


def _named_quaternion_components(ctx, dim: int) -> set[int]:
    """Explicit, paired quaternion channels; one component is not a motor.

    Require matching action/state names and at least two components with the
    same stem. A lone name or an incomplete/mismatched schema is ambiguous and
    keeps the existing detector behavior. Euler angles and named joint axes
    are deliberately outside this rule.
    """
    an, sn = ctx.action_names, ctx.state_names
    if an is None or sn is None or len(an) != dim or len(sn) != dim:
        return set()
    groups: dict[str, list[tuple[int, str]]] = {}
    for j, (a, s) in enumerate(zip(an, sn)):
        if canonical(a) != canonical(s):
            continue
        match = _QUAT_COMPONENT.fullmatch(a.lower().strip())
        if match and _QUAT_COMPONENT.fullmatch(s.lower().strip()):
            groups.setdefault(match.group("stem"), []).append((j, match.group("axis")))
    # Repeated axis labels make the representation ambiguous: keep the old
    # treatment rather than trusting a partly duplicated schema.
    return {j for group in groups.values()
            if len(group) >= 2 and len({axis for _, axis in group}) == len(group)
            for j, _ in group}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal [start, end) runs of True in a boolean array."""
    if not mask.any():
        return []
    edges = np.flatnonzero(np.diff(mask.astype(np.int8)))
    starts = np.r_[0, edges + 1]
    ends = np.r_[edges, len(mask) - 1]
    keep = mask[starts]
    return [(int(s), int(e) + 1) for s, e, k in zip(starts, ends, keep) if k]


class IdleSegmentsCheck(Check):
    id = "idle-segments"
    title = "Idle segments (policy learns to do nothing)"

    # A frame is idle when the command does not change AND (when state is
    # recorded) the robot does not move: a held command while the arm is
    # still travelling, or a constant velocity command, is not idling.
    # Where the idle sits matters: a long still start teaches the policy to
    # wait at t=0 (the "robot never starts" postmortem); stopping after the
    # task is done is correct behaviour unless it dominates the episode.
    # Without recorded state the check judges from commands alone, and a
    # constant command is only idling when it commands nothing: a named
    # velocity command held at a non-neutral level is constant MOTION
    # (the base driving at 0.5 m/s), the classic false positive of the
    # old commands-only fallback.

    def _neutral_levels(self, action: np.ndarray, vel: set[int], eps: np.ndarray) -> dict[int, tuple[float, float]]:
        """Modal (parked) level of each velocity-named dim, with a tolerance
        wide enough to hold the modal bin: dim -> (level, tolerance)."""
        out = {}
        for j in vel:
            x = action[:, j]
            x = x[np.isfinite(x)]
            if len(x) < 20:
                continue
            lo, hi = np.percentile(x, [1, 99])
            if hi - lo <= 1e-8:
                continue
            hist, edges = np.histogram(np.clip(x, lo, hi), bins=50, range=(lo, hi))
            peak = int(np.argmax(hist))
            members = x[(x >= edges[peak]) & (x <= edges[peak + 1])]
            if not len(members):
                continue
            tol = max(float(eps[j]), float(edges[peak + 1] - edges[peak]))
            out[j] = (float(np.median(members)), tol)
        return out

    def run(self, ctx, cfg: CheckConfig) -> CheckResult:
        res = CheckResult(self.id, self.title)
        action = ctx.action
        if action is None:
            return self.skip("action column missing")
        fps = ctx.fps or 30.0
        finite_action = np.where(np.isfinite(action), action, np.nan)
        with np.errstate(invalid="ignore"):
            raw_eps = cfg.idle_eps_frac * np.nanstd(finite_action, axis=0)
        # an all-NaN dim (padding, dead sensor) has no std: give it the floor
        # rather than letting NaN poison every comparison on that dim
        eps = np.maximum(1e-8, np.where(np.isfinite(raw_eps), raw_eps, 0.0))
        state = ctx.state
        # the robot "did not move" over a run when every state dim stays
        # within a sliver of its dataset range (robust to sensor jitter,
        # which defeats a per-frame test)
        srange = None
        if state is not None:
            srange = np.nanpercentile(state, 99, axis=0) - np.nanpercentile(state, 1, axis=0)
            live_s = srange > 1e-8
        else:
            # commands-only fallback: velocity-named dims idle at their modal
            # level, not merely when unchanged (a held drive command is motion)
            neutral = self._neutral_levels(
                action, velocity_dims(ctx.action_names, action.shape[1]), eps
            )
        min_run = max(2, int(round(cfg.idle_min_seconds * fps)))

        n_flagged = 0
        worst_frac = 0.0
        n_eps = 0
        for ep in ctx.episode_ids():
            rows = ctx.rows_for(ep)
            if len(rows) < 3:
                continue
            n_eps += 1
            step = np.abs(np.diff(action[rows], axis=0))
            # a non-finite step carries no evidence of motion: it must not make
            # every frame look moving (one Inf, or an all-NaN padding dim, used
            # to blind the whole check)
            unchanged = (step < eps) | ~np.isfinite(step)
            if state is None:
                for j, (z, tol) in neutral.items():
                    unchanged[:, j] = np.abs(action[rows][1:, j] - z) <= tol
            still = unchanged.all(axis=1)
            idle = np.r_[still[0], still]  # frame 0 idles iff the first step does
            runs = [(s, e) for s, e in _runs(idle) if e - s >= min_run]
            if srange is not None and live_s.any():
                st = state[rows]

                def robot_still(s0: int, e0: int) -> bool:
                    seg = st[s0:e0][:, live_s]
                    moved = np.nanmax(seg, axis=0) - np.nanmin(seg, axis=0)
                    return bool((moved <= cfg.idle_state_frac * srange[live_s]).all())

                runs = [(s0, e0) for s0, e0 in runs if robot_still(s0, e0)]
            n = len(rows)
            idle_frames = sum(e - s for s, e in runs)
            frac = idle_frames / n
            worst_frac = max(worst_frac, frac)
            lead_s = (runs[0][1] / fps) if runs and runs[0][0] == 0 else 0.0
            trail_s = ((runs[-1][1] - runs[-1][0]) / fps) if runs and runs[-1][1] == n else 0.0
            heavy = frac > cfg.idle_warn_fraction
            starts_idle = lead_s > 0 and lead_s < n / fps  # all-idle episodes are stuck-actuator's
            if not (heavy or starts_idle or trail_s):
                continue
            parts = []
            if heavy:
                parts.append(f"{frac:.0%} of frames idle in runs >= {cfg.idle_min_seconds:g}s")
            if starts_idle:
                parts.append(f"starts idle for {lead_s:.1f}s (teaches waiting at the start)")
            if trail_s:
                parts.append(f"ends with {trail_s:.1f}s idle")
            sev = Severity.WARN if (heavy or starts_idle) else Severity.INFO
            if sev == Severity.WARN:
                n_flagged += 1
            res.findings.append(
                Finding(
                    self.id,
                    sev,
                    f"episode {ep}: " + "; ".join(parts)
                    + ("" if sev == Severity.WARN else " - trim if you want shorter episodes"),
                    episode_index=ep,
                    details={"idle_fraction": frac, "idle_runs": len(runs),
                             "leading_idle_s": lead_s, "trailing_idle_s": trail_s},
                )
            )
        n_tail = sum(1 for f in res.findings if f.severity == Severity.INFO)
        if state is not None:
            basis = ""
        elif neutral:
            basis = (" (no state recorded: judged from commands alone; velocity-named dims "
                     "count as moving unless parked at their usual level)")
        else:
            basis = " (no state recorded: judged from commands alone)"
        if not n_flagged:
            res.summary = (
                f"no episode starts idle or idles >= {cfg.idle_warn_fraction:.0%}"
                + (f"; {n_tail} end with a still tail" if n_tail else "")
            )
        else:
            res.summary = f"{n_flagged}/{n_eps} episodes flagged; worst {worst_frac:.0%} idle"
        res.summary += basis
        return res


class StuckActuatorCheck(Check):
    id = "stuck-actuator"
    title = "Stuck actuators (joints that never move)"

    # A joint is stuck in an episode when its commanded range there is a
    # sliver of its range across the dataset. Frame-to-frame differences
    # are the wrong statistic: piecewise-constant commands (quantized
    # servos, low-rate teleop, binary grippers) read as "static" on most
    # frames while sweeping the joint's whole range.

    def run(self, ctx, cfg: CheckConfig) -> CheckResult:
        res = CheckResult(self.id, self.title)
        action = ctx.action
        if action is None:
            return self.skip("action column missing")
        n = action.shape[1]
        quat = _named_quaternion_components(ctx, n)
        named_grip, inferred_grip = action_gripper_dims(ctx)
        grip = (named_grip | inferred_grip) - quat
        # on/off commands the slot prior misses (odd layouts, e.g. a 7-dim
        # bimanual pair): a shut/open command idles legitimately, so it gets
        # the inferred-gripper treatment everywhere below
        toggles = toggle_dims(ctx, exclude=named_grip | inferred_grip
                              | velocity_dims(ctx.action_names, n))
        grip |= toggles - quat
        # velocity commands (base twist, named or recognised structurally) sit
        # at exactly zero whenever that axis is not driven: not a dead motor
        vel = velocity_dims(ctx.action_names, n) | structural_velocity_dims(ctx)
        lo = np.nanpercentile(action, 1, axis=0)
        hi = np.nanpercentile(action, 99, axis=0)
        glob = hi - lo
        live = [j for j in range(n) if glob[j] > 1e-8]  # constant dims: check 8
        if not live:
            return self.skip("no action dim varies (see nan-and-normalization)")
        eps_ids = [ep for ep in ctx.episode_ids() if len(ctx.rows_for(ep)) >= 3]
        if not eps_ids:
            return self.skip("no episode long enough")
        ep_range = np.stack(
            [np.nanmax(action[ctx.rows_for(ep)], axis=0) - np.nanmin(action[ctx.rows_for(ep)], axis=0)
             for ep in eps_ids]
        )  # (episodes, dims)
        still = ep_range < cfg.stuck_range_frac * np.maximum(glob, 1e-12)
        n_eps = len(eps_ids)

        # 1. episodes where nothing moves at all: aborted/empty recordings
        dead = [eps_ids[i] for i in range(n_eps) if still[i, live].all()]
        dead_set = set(dead)
        if dead:
            res.findings.append(Finding(
                self.id, Severity.WARN,
                f"{len(dead)}/{n_eps} episodes where no joint moves at all: {dead[:10]}"
                f"{'...' if len(dead) > 10 else ''} - aborted or empty recordings "
                "that teach the policy to do nothing",
                details={"episodes": dead},
            ))

        # 2. a joint that moves in most episodes but not in a few: the motor
        #    died or was disabled during those recordings. A joint idle in
        #    (nearly) every episode is an unused DOF for this task - INFO.
        for j in live:
            if j in named_grip and j not in quat:
                continue
            stuck_eps = [eps_ids[i] for i in range(n_eps) if still[i, j] and eps_ids[i] not in dead_set]
            if not stuck_eps:
                continue
            share = len(stuck_eps) / n_eps
            if share >= cfg.stuck_unused_share:
                sev, why = Severity.INFO, "an unused degree of freedom for this task?"
            elif share <= cfg.stuck_warn_share:
                sev, why = Severity.WARN, "it moves in the others - dead or disabled motor during those recordings?"
            else:
                sev, why = Severity.INFO, "the task may not need it in every episode"
            name = f" ({ctx.action_names[j]})" if ctx.action_names and len(ctx.action_names) == n else ""
            if j in quat:
                # A quaternion component can stay nearly fixed while other
                # components vary. Keep the observed stasis, not a motor claim.
                sev, why = Severity.INFO, ("one quaternion component stayed nearly fixed; "
                                           "inspect the full rotation before inferring a motor fault")
            elif j in inferred_grip or j in toggles:  # a shut/open gripper idles legitimately: report, do not gate
                sev, why = Severity.INFO, why + (" [dim looks like an unnamed gripper]" if j in inferred_grip
                                                 else " [two-level on/off command]")
            elif j in vel:
                sev, why = Severity.INFO, ("a velocity command at rest - that axis was not "
                                           "driven in those episodes, not a dead motor")
            res.findings.append(Finding(
                self.id, sev,
                f"{'quaternion component' if j in quat else 'joint'} {j}{name} "
                f"does not move in {len(stuck_eps)}/{n_eps} episodes "
                f"{stuck_eps[:8]}{'...' if len(stuck_eps) > 8 else ''} - {why}",
                details={"joint": j, "episodes": stuck_eps, "share": share,
                         **({"representation": "quaternion_component"} if j in quat else {})},
            ))

        # 3. pick/place task where the gripper never actuates
        g_dims = sorted(grip)
        for g in g_dims:
            if g not in live:
                continue
            idle_g = []
            for i, ep in enumerate(eps_ids):
                meta = ctx.meta_for(ep)
                if ep in dead_set or not meta:
                    continue
                if any(w in " ".join(meta.tasks).lower() for w in _PICK_WORDS) and \
                        ep_range[i, g] < 0.05 * glob[g]:
                    idle_g.append(ep)
            if idle_g:
                unused = len(idle_g) / n_eps >= cfg.stuck_unused_share
                res.findings.append(Finding(
                    self.id, Severity.INFO if unused else Severity.WARN,
                    f"gripper (action dim {g}) never actuates in {len(idle_g)}/{n_eps} "
                    f"pick/place episode(s): {idle_g[:10]}{'...' if len(idle_g) > 10 else ''}"
                    + (" - that arm looks unused in this task" if unused else ""),
                    details={"joint": g, "episodes": idle_g},
                ))

        # 4. commanded but not followed: the leader moves, the follower's
        #    measured position does not (dead / unpowered follower motor).
        #    Action-only checks cannot see this - the commands look healthy.
        res.findings.extend(self._not_followed(ctx, cfg, eps_ids, dead_set))

        if not any(f.severity >= Severity.WARN for f in res.findings):
            res.summary = "every joint moves wherever the dataset uses it"
        else:
            gated = [f for f in res.findings if f.severity >= Severity.WARN]
            flagged = {e for f in gated for e in f.details.get("episodes", [])}
            dataset_wide = sum(1 for f in gated if not f.details.get("episodes"))
            parts = []
            if flagged:
                parts.append(f"{len(flagged)}/{n_eps} episodes with stuck joints")
            if dataset_wide:
                parts.append(f"{dataset_wide} joint(s) never follow their commands")
            res.summary = "; ".join(parts) or f"{len(gated)} stuck-actuator finding(s)"
        return res

    def _not_followed(self, ctx, cfg, eps_ids, dead_set) -> list[Finding]:
        state, action = ctx.state, ctx.action
        if state is None or state.shape[1] != action.shape[1]:
            return []
        n = action.shape[1]
        quat = _named_quaternion_components(ctx, n)
        sn, an = ctx.state_names, ctx.action_names
        have_names = sn is not None and an is not None and len(sn) == n == len(an)
        a_rng = np.nanpercentile(action, 99, axis=0) - np.nanpercentile(action, 1, axis=0)
        s_rng = np.nanpercentile(state, 99, axis=0) - np.nanpercentile(state, 1, axis=0)
        live = a_rng[a_rng > 1e-8]
        typical = float(np.median(live)) if len(live) else 0.0
        out: list[Finding] = []
        pairs = []
        frozen = []  # unnamed dims commanded but never measured moving
        checked = 0  # unnamed dims that could vouch for the layout
        for j in range(n):
            # a joint commanded over a sliver of the robot's typical joint range
            # is noise, not motion the follower should reproduce
            if a_rng[j] <= 1e-8 or a_rng[j] < 0.01 * typical:
                continue
            # per dim: a meaningful name on both sides vouches for the pairing;
            # "motor_3" vouches for nothing and needs the data to agree
            named = have_names and not is_generic([sn[j]]) and not is_generic([an[j]])
            if named:
                if canonical(sn[j]) != canonical(an[j]):
                    continue
                if s_rng[j] < 0.01 * a_rng[j]:
                    # same joint by name, commanded everywhere, never measured moving
                    out.append(Finding(
                        self.id, Severity.INFO if j in quat else Severity.WARN,
                        (f"quaternion component {j} ({an[j]}): commanded across the dataset "
                         "but its measured component stays fixed - inspect the full rotation"
                         if j in quat else
                         f"joint {j} ({an[j]}): commanded across the dataset but its measured "
                         "position never changes - follower motor dead or unpowered, or the "
                         "state is not actually recorded"),
                        details={"joint": j, "kind": "never_followed",
                                 **({"representation": "quaternion_component"} if j in quat else {})},
                    ))
                    continue
                pairs.append(j)
            else:
                # unnamed: only dims where action demonstrably tracks state
                ok = np.isfinite(state[:, j]) & np.isfinite(action[:, j])
                if ok.sum() < 20:
                    continue
                if np.ptp(state[ok, j]) <= 1e-8:
                    # never measured moving: judged below, once the other
                    # dims have shown that state[j] and action[j] line up
                    if len(np.unique(action[ok, j])) > 2:
                        frozen.append(j)
                    continue
                checked += 1
                # judge tracking on the episodes where the state moves, so the
                # ones where it is stuck cannot hide the joint from this test
                moving = [ctx.rows_for(ep) for ep in eps_ids]
                moving = [r for r in moving if np.ptp(state[r, j]) > 1e-8]
                if not moving:
                    # flat within every episode, at a different rest each time
                    if len(np.unique(action[ok, j])) > 2:
                        frozen.append(j)
                        checked -= 1
                    continue
                rows = np.concatenate(moving)
                rows = rows[ok[rows]]
                if len(rows) < 20 or np.ptp(state[rows, j]) <= 1e-8:
                    continue
                corr = float(np.corrcoef(state[rows, j], action[rows, j])[0, 1])
                a_span = np.subtract(*np.nanpercentile(action[rows, j], [99, 1]))
                s_span = np.subtract(*np.nanpercentile(state[rows, j], [99, 1]))
                if corr >= cfg.calib_min_corr and s_span > 1e-8 and 0.5 <= a_span / s_span <= 2.0:
                    pairs.append(j)
        # most other dims tracking their command is what says this is a joint
        # layout, not a state vector in some other space or zero padding
        if len(pairs) >= 2 and 2 * len(pairs) > checked:
            for j in frozen:
                name = f" ({an[j]})" if an and len(an) == n else ""
                out.append(Finding(
                    self.id, Severity.INFO if j in quat else Severity.WARN,
                    f"joint {j}{name}: commanded but its measured position never changes, while "
                    f"{len(pairs)} other joint(s) follow theirs - follower motor dead or unpowered, "
                    "or the state is not actually recorded",
                    details={"joint": j, "kind": "never_followed"}))
        for j in pairs:
            bad = []
            for ep in eps_ids:
                if ep in dead_set:
                    continue
                rows = ctx.rows_for(ep)
                if len(rows) < 10:
                    continue
                # p5-p95: a command held for a couple of frames is a blip the
                # follower may legitimately lag, not sustained motion
                a5, a95 = np.nanpercentile(action[rows, j], [5, 95])
                s5, s95 = np.nanpercentile(state[rows, j], [5, 95])
                a_ep = (a95 - a5) / a_rng[j]
                s_ep = (s95 - s5) / max(s_rng[j], 1e-12)
                if a_ep >= cfg.follow_min_command and s_ep < cfg.follow_ratio * a_ep:
                    bad.append((ep, a_ep, s_ep))
            if not bad:
                continue
            name = f" ({an[j]})" if an and len(an) == n else ""
            ep0, a0, s0 = max(bad, key=lambda x: x[1] - x[2])
            out.append(Finding(
                self.id, Severity.INFO if j in quat else Severity.WARN,
                f"{'quaternion component' if j in quat else 'joint'} {j}{name}: "
                f"commanded to move but the measured {'component' if j in quat else 'follower'} did not in "
                f"{len(bad)}/{len(eps_ids)} episode(s) {[b[0] for b in bad][:8]}"
                f"{'...' if len(bad) > 8 else ''} (e.g. episode {ep0}: commanded {a0:.0%} of "
                f"its range, moved {s0:.0%}) - "
                + ("inspect the full rotation before inferring a motor fault" if j in quat
                   else "dead or disabled follower motor, or blocked joint"),
                details={"joint": j, "kind": "not_followed", "episodes": [b[0] for b in bad],
                         **({"representation": "quaternion_component"} if j in quat else {})},
            ))
        return out

