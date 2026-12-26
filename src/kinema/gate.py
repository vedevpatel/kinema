"""CI gate: compare a bounded audit against a committed baseline.

The gate answers one question: did this dataset get worse since the
baseline was recorded? It fails on new FAILs and on health-score drops
beyond a tolerance, never on inherited state alone - a gate that fails on
pre-existing defects gets uninstalled, so inherited FAILs are reported but
do not fail the run.

Determinism comes from the engine's spread sampling (sorted episode ids,
no randomness), so the same dataset revision at the same --max-episodes
audits the same episodes every run. A dataset that changes content between
runs can shift the sample; pin the dataset revision (owner/name@commit) in
CI if that matters.
"""

from __future__ import annotations

from kinema.report import unchecked_in_dict

from dataclasses import dataclass, field
from typing import Any

# Comparison order for verdicts. SKIP is excluded everywhere: it is not a
# verdict on the data, only a statement that the check did not run.
_RANK = {"PASS": 0, "INFO": 1, "WARN": 2, "FAIL": 3}

BASELINE_FORMAT = 1


@dataclass
class GateDiff:
    """Result of comparing the current audit against the baseline."""

    passed: bool
    new_fails: list[str] = field(default_factory=list)
    new_warns: list[str] = field(default_factory=list)
    regressions: list[dict[str, str]] = field(default_factory=list)
    score_baseline: int | None = None
    score_current: int = 0
    score_tolerance: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def score_regression(self) -> int:
        if self.score_baseline is None:
            return 0
        return max(0, self.score_baseline - self.score_current)


def verdicts_of(report_dict: dict[str, Any]) -> dict[str, str]:
    """check id -> stored verdict string, one per check in the report."""
    return {c["id"]: c.get("verdict", "SKIP") for c in report_dict.get("checks", [])}


def baseline_from_report(
    report_dict: dict[str, Any],
    *,
    engine_version: str,
    max_episodes: int | None,
) -> dict[str, Any]:
    """The compact baseline file committed alongside the dataset repo."""
    return {
        "gate_baseline": BASELINE_FORMAT,
        "source": report_dict.get("source", ""),
        "engine_version": engine_version,
        "score_model": report_dict.get("score_model", "?"),
        "score": report_dict.get("score", 0),
        "max_episodes": max_episodes,
        "verdicts": verdicts_of(report_dict),
    }


def diff_reports(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    engine_version: str,
    score_tolerance: int = 0,
    fail_on_new_warn: bool = False,
) -> GateDiff:
    """Compare a stored baseline against the current report dict.

    Fails when (a) any check FAILs that was not FAIL in the baseline (new
    checks count: a check with no baseline verdict that FAILs now is a new
    FAIL), or (b) the health score drops more than `score_tolerance` points.
    WARN-level movement is reported and only fails the run with
    `fail_on_new_warn`.
    """
    base_v: dict[str, str] = dict(baseline.get("verdicts", {}))
    cur_v = verdicts_of(current)
    out = GateDiff(
        passed=True,
        score_baseline=baseline.get("score"),
        score_current=current.get("score", 0),
        score_tolerance=score_tolerance,
    )

    if baseline.get("engine_version") and baseline["engine_version"] != engine_version:
        out.notes.append(
            f"baseline was recorded with engine {baseline['engine_version']}, "
            f"current engine is {engine_version}; verdicts from new or changed "
            "checks count as new"
        )
    if baseline.get("score_model") and baseline["score_model"] != current.get("score_model"):
        out.notes.append(
            f"score model changed ({baseline['score_model']} -> {current.get('score_model')}); "
            "score comparison crosses models"
        )

    for check_id, now in sorted(cur_v.items()):
        was = base_v.get(check_id)
        if was is None:
            if now == "FAIL":
                out.new_fails.append(check_id)
                out.notes.append(f"{check_id}: no baseline verdict (new check), FAIL now")
            elif now == "WARN":
                out.new_warns.append(check_id)
                out.notes.append(f"{check_id}: no baseline verdict (new check), WARN now")
            continue
        if was == "SKIP" or now == "SKIP":
            if was == "FAIL" and now == "SKIP":
                out.notes.append(
                    f"{check_id}: FAIL in baseline but did not run now (SKIP) - "
                    "the gate passed without re-measuring it"
                )
            elif was == "SKIP" and now == "FAIL":
                out.new_fails.append(check_id)
                out.notes.append(f"{check_id}: SKIP in baseline, FAIL now")
            continue
        if now == "FAIL" and was != "FAIL":
            out.new_fails.append(check_id)
        elif now == "WARN" and _RANK.get(was, -1) < _RANK["WARN"]:
            out.new_warns.append(check_id)
        if _RANK.get(now, -1) > _RANK.get(was, -1):
            out.regressions.append({"check": check_id, "was": was, "now": now})

    for check_id, was in sorted(base_v.items()):
        if check_id not in cur_v and was != "SKIP":
            out.notes.append(f"{check_id}: in baseline ({was}) but no longer runs")

    if out.new_fails:
        out.passed = False
    if out.score_regression > score_tolerance:
        out.passed = False
        out.notes.append(
            f"score dropped {out.score_regression} points "
            f"(tolerance {score_tolerance})"
        )
    if fail_on_new_warn and (out.new_warns or out.regressions):
        out.passed = False
    return out


def render_gate_summary(
    diff: GateDiff | None,
    current: dict[str, Any],
    *,
    baseline_path: str | None,
    wrote_baseline: str | None = None,
) -> str:
    """Markdown summary for the console and $GITHUB_STEP_SUMMARY."""
    lines = ["## kinema gate", ""]
    src = current.get("source", "?")
    score = current.get("score", "?")
    verdict = current.get("verdict", "?")
    eps = current.get("episodes", "?")
    sampled = " (sampled)" if current.get("truncated") else ""
    lines.append(f"**{src}** - {eps} episodes{sampled}, score **{score}**, verdict **{verdict}**")
    lines.append("")
    blind = unchecked_in_dict(current)
    if blind:
        lines.append(f"**Partial audit:** {', '.join(blind)} did not run, so the score covers only part of the data.")
        lines.append("")
    if wrote_baseline is not None:
        lines.append(f"Baseline recorded to `{wrote_baseline}`. Commit it so future runs compare against it.")
        return "\n".join(lines) + "\n"
    if diff is None:
        lines.append("No baseline given; audit only. Run with `--write-baseline` to record one.")
        return "\n".join(lines) + "\n"

    lines.append(f"Baseline: `{baseline_path}` (score {diff.score_baseline}) - gate **{'PASSED' if diff.passed else 'FAILED'}**")
    lines.append("")
    if diff.new_fails:
        lines.append("**New FAILs (fail the gate):**")
        lines += [f"- `{c}`" for c in diff.new_fails]
        lines.append("")
    if diff.new_warns:
        lines.append("**New WARNs (reported):**")
        lines += [f"- `{c}`" for c in diff.new_warns]
        lines.append("")
    if diff.regressions:
        lines.append("**Severity regressions:**")
        lines += [f"- `{r['check']}`: {r['was']} -> {r['now']}" for r in diff.regressions]
        lines.append("")
    if diff.score_baseline is not None:
        lines.append(
            f"Score: {diff.score_baseline} -> {diff.score_current} "
            f"(tolerance {diff.score_tolerance})"
        )
        lines.append("")
    if diff.notes:
        lines.append("**Notes:**")
        lines += [f"- {n}" for n in diff.notes]
        lines.append("")
    if diff.passed:
        lines.append("No new FAILs and no score regression beyond tolerance.")
    return "\n".join(lines) + "\n"
