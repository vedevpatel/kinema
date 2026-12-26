"""Command-line interface.

  <name> check DATASET [--policy pi0] [--video] [--max-episodes N] [--config PATH]
                      [--json [PATH]] [--markdown [PATH]] [--fail-on fail|warn]
  <name> report REPORT.json [--markdown [PATH]]
  <name> fix DATASET --output DIR [--dry-run] [--json [PATH]]
  <name> synth PATH [--episodes N] [--defects a,b,c]
  <name> mcp

DATASET is a local directory, a .zip, or a Hub repo id (owner/name or
hf://owner/name, optionally @revision to pin a branch, tag or commit).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from kinema import __version__
from kinema.checks import ALL_CHECKS, CheckConfig, Severity, load_config_overrides
from kinema.dataset import DatasetError, load_dataset
from kinema.gate import baseline_from_report, diff_reports, render_gate_summary, verdicts_of
from kinema.report import (
    DatasetReport,
    render_console,
    render_json,
    render_markdown,
    report_from_dict,
    report_to_dict,
    unchecked_in_dict,
)

# Below this many sampled episodes a check verdict can still flip as the
# sample grows (observed on the finding-#11 scale ladder: robocasa stats-drift
# and outlier-episodes, DROID stuck-actuator, all stable only from ~250).
_SAMPLED_VERDICT_MIN_EPISODES = 250


def _positive_int(text: str) -> int:
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer")
    if v < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {v}")
    return v


def _audit(args) -> DatasetReport | None:
    """Shared audit runner for `check` and `gate`. Returns the report, or
    None with the error already printed (exit 2 at the caller)."""
    try:
        overrides = load_config_overrides(args.config) if args.config else {}
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return None
    cfg = CheckConfig(video=args.video, policy=args.policy, **overrides)
    try:
        ctx = load_dataset(args.source, max_episodes=args.max_episodes, video=args.video)
    except DatasetError as e:
        print(f"error: {e}", file=sys.stderr)
        return None

    if (
        args.max_episodes is not None
        and args.max_episodes < _SAMPLED_VERDICT_MIN_EPISODES
        and ctx.truncated
    ):
        print(
            f"note: sampled audit of {ctx.total_episodes} episodes - verdicts below "
            f"~{_SAMPLED_VERDICT_MIN_EPISODES} sampled episodes can flip either way; "
            "a full load is conclusive",
            file=sys.stderr,
        )

    args._ctx = ctx  # the gate's clip step reuses the loaded dataset
    report = DatasetReport(
        unread_columns=ctx.unread_columns,
        frames_without_command=ctx.frames_without_command,
        source=args.source,
        format_version=ctx.format_version,
        episodes=ctx.total_episodes,
        frames=ctx.row_count,
        fps=ctx.fps,
        truncated=ctx.truncated,
    )
    for check in ALL_CHECKS:
        try:
            report.results.append(check.run(ctx, cfg))
        except Exception as e:  # noqa: BLE001 - one broken check must not sink the audit
            report.results.append(
                check.skip(f"check crashed: {type(e).__name__}: {e}")
            )
    return report


def _run_checks(args) -> int:
    report = _audit(args)
    if report is None:
        return 2

    if args.json is not None:
        payload = render_json(report)
        if args.json == "-":
            print(payload)
        else:
            with open(args.json, "w") as f:
                f.write(payload + "\n")
    if args.markdown is not None:
        md = render_markdown(report)
        if args.markdown == "-":
            print(md)
        else:
            with open(args.markdown, "w") as f:
                f.write(md + "\n")
    if args.json != "-" and args.markdown != "-":
        render_console(report)

    gate = Severity.FAIL if args.fail_on == "fail" else Severity.WARN
    return 1 if report.verdict >= gate else 0


def _run_gate(args) -> int:
    if args.score_tolerance < 0:
        print("error: --score-tolerance must be >= 0", file=sys.stderr)
        return 2
    report = _audit(args)
    if report is None:
        return 2
    current = report_to_dict(report)

    baseline = None
    if args.baseline is not None:
        try:
            with open(args.baseline) as f:
                baseline = json.load(f)
        except (OSError, ValueError) as e:
            print(f"error: cannot read baseline {args.baseline}: {e}", file=sys.stderr)
            return 2
        if not isinstance(baseline.get("verdicts"), dict):
            print(
                f"error: {args.baseline} is not a gate baseline (no verdicts map); "
                "record one with --write-baseline",
                file=sys.stderr,
            )
            return 2

    diff = None
    if baseline is not None:
        diff = diff_reports(
            baseline,
            current,
            engine_version=__version__,
            score_tolerance=args.score_tolerance,
            fail_on_new_warn=args.fail_on_new_warn,
            allow_unchecked=args.allow_unchecked,
            local_source=os.path.exists(args.source),
        )

    if args.write_baseline is not None:
        payload = baseline_from_report(
            current, engine_version=__version__, max_episodes=args.max_episodes
        )
        with open(args.write_baseline, "w") as f:
            f.write(json.dumps(payload, indent=2) + "\n")
        blind = unchecked_in_dict(current)
        if blind:
            print(f"warning: the baseline comes from a partial audit: {', '.join(blind)} did not run",
                  file=sys.stderr)

    summary = render_gate_summary(
        diff, current, baseline_path=args.baseline, wrote_baseline=args.write_baseline
    )
    if args.markdown is not None:
        if args.markdown == "-":
            print(summary)
        else:
            with open(args.markdown, "w") as f:
                f.write(summary)
    if args.json is not None:
        payload = {
            "gate": 1,
            "passed": None if diff is None else diff.passed,
            "engine_version": __version__,
            "score_model": current.get("score_model"),
            "score": current.get("score"),
            "score_baseline": None if diff is None else diff.score_baseline,
            "score_tolerance": args.score_tolerance,
            "new_fails": [] if diff is None else diff.new_fails,
            "new_warns": [] if diff is None else diff.new_warns,
            "regressions": [] if diff is None else diff.regressions,
            "notes": [] if diff is None else diff.notes,
            "unchecked": [] if diff is None else diff.unchecked,
            "verdicts": verdicts_of(current),
            "report": current,
        }
        text = json.dumps(payload, indent=2, default=str)
        if args.json == "-":
            print(text)
        else:
            with open(args.json, "w") as f:
                f.write(text + "\n")
    if getattr(args, "clips_dir", None):
        from pathlib import Path

        from kinema.gate_clips import write_gate_clips

        clips = write_gate_clips(args._ctx, report, Path(args.clips_dir))
        if clips:
            lines = ["", "**Evidence clips** (in the `" + args.clips_dir + "` folder):"]
            lines += [f"- `{c['file']}`: {c['severity']} {c['check']}, camera {c['camera']}, episode {c['episode']}" for c in clips]
            extra = "\n".join(lines) + "\n"
            if args.markdown not in (None, "-"):
                with open(args.markdown, "a") as f:
                    f.write(extra)
            else:
                print(extra)
    if args.markdown is None and args.json != "-":
        print(summary)

    if diff is None:
        return 0
    return 0 if diff.passed else 1


def _report(args) -> int:
    with open(args.report_json) as f:
        report = report_from_dict(json.load(f))
    if args.markdown is not None:
        md = render_markdown(report)
        if args.markdown == "-":
            print(md)
        else:
            with open(args.markdown, "w") as f:
                f.write(md + "\n")
    else:
        render_console(report)
    return 0


def _fix(args) -> int:
    from kinema.fix import fix_stats, render

    report = None
    try:
        report_path = None if args.json in (None, "-") else Path(args.json).expanduser()
        if report_path is not None:
            source = Path(args.source.strip()).expanduser()
            if (not args.source.strip().startswith("hf://") and source.exists()
                    and (report_path.resolve() == source.resolve()
                         or source.resolve() in report_path.resolve().parents)):
                raise DatasetError("the JSON report must be outside the source dataset")
            if report_path.exists() or report_path.is_symlink():
                raise DatasetError("the JSON report path already exists; give a new file")
            if not report_path.parent.is_dir():
                raise DatasetError("the JSON report's parent directory must exist")
        report = fix_stats(args.source, args.output, dry_run=args.dry_run)
        if args.json is not None:
            payload = json.dumps(report.to_dict(), indent=2, allow_nan=False)
            if report_path is None:
                print(payload)
            else:
                with report_path.open("x") as f:
                    f.write(payload + "\n")
    except (DatasetError, OSError, ValueError) as e:
        suffix = (f" (copy already written to {report.output})"
                  if report is not None and report.output else "")
        print(f"error: {e}{suffix}", file=sys.stderr)
        return 2
    if args.json != "-":
        print(render(report))
    return 0 if report.ok else 1


def _synth(args) -> int:
    from kinema.fixtures.synth import make_dataset

    defects = [d.strip() for d in args.defects.split(",") if d.strip()]
    make_dataset(args.path, episodes=args.episodes, defects=defects)
    print(f"synthetic dataset written to {args.path} (defects: {defects or 'none'})")
    return 0


def _mcp(args) -> int:
    from kinema.mcp_server import main as serve

    return serve()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="kinema",
        description="Quality checks for LeRobot robot-learning datasets.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="run all checks on a dataset")
    p_check.add_argument("source", help="local dir, .zip, or Hub repo id (owner/name)")
    p_check.add_argument("--policy", default=None, help="target policy: act, diffusion, smolvla, pi0, pi05, pi0_fast")
    p_check.add_argument("--video", action="store_true", help="include video checks (needs the video extra)")
    p_check.add_argument("--max-episodes", type=_positive_int, default=None, help="audit a sample of N episodes, spread across the dataset (Hub downloads fetch only the shards they live in)")
    p_check.add_argument("--config", default=None, help="JSON file of threshold overrides (CheckConfig field names)")
    p_check.add_argument("--json", nargs="?", const="-", default=None, help="write JSON report (to PATH, or stdout)")
    p_check.add_argument("--markdown", nargs="?", const="-", default=None, help="write markdown report (to PATH, or stdout)")
    p_check.add_argument("--fail-on", choices=["fail", "warn"], default="fail", help="exit 1 on this severity or worse (default: fail)")
    p_check.set_defaults(func=_run_checks)

    p_gate = sub.add_parser("gate", help="CI gate: bounded audit compared against a committed baseline")
    p_gate.add_argument("source", help="local dir, .zip, or Hub repo id (owner/name)")
    p_gate.add_argument("--policy", default=None, help="target policy: act, diffusion, smolvla, pi0, pi05, pi0_fast")
    p_gate.add_argument("--video", action="store_true", help="include video checks (needs the video extra)")
    p_gate.add_argument("--max-episodes", type=_positive_int, default=50, help="audit a deterministic sample of N episodes (default: 50)")
    p_gate.add_argument("--config", default=None, help="JSON file of threshold overrides (CheckConfig field names)")
    p_gate.add_argument("--baseline", default=None, help="gate baseline JSON to compare against")
    p_gate.add_argument("--write-baseline", default=None, help="record this run as the gate baseline at PATH")
    p_gate.add_argument("--score-tolerance", type=int, default=0, help="allowed health-score drop vs baseline (default: 0)")
    p_gate.add_argument("--fail-on-new-warn", action="store_true", help="also fail on new WARNs and regressions to WARN or worse")
    p_gate.add_argument("--allow-unchecked", action="store_true", help="pass even if something the baseline checked cannot be checked now (e.g. a column was removed on purpose)")
    p_gate.add_argument("--json", nargs="?", const="-", default=None, help="write gate result JSON (to PATH, or stdout)")
    p_gate.add_argument("--markdown", nargs="?", const="-", default=None, help="write gate summary markdown (to PATH, or stdout)")
    p_gate.add_argument("--clips-dir", default=None, help="write short evidence clips of flagged episodes here (local datasets with video; needs ffmpeg)")
    p_gate.set_defaults(func=_run_gate)

    p_report = sub.add_parser("report", help="re-render a saved JSON report")
    p_report.add_argument("report_json")
    p_report.add_argument("--markdown", nargs="?", const="-", default=None)
    p_report.set_defaults(func=_report)

    p_fix = sub.add_parser("fix", help="recompute stale normalization stats into a copy (the original is never edited)")
    p_fix.add_argument("source", help="local LeRobot dir, .zip, or Hub repo id (owner/name)")
    p_fix.add_argument("--output", "-o", default=None, help="new directory for the repaired copy (a Hub source is downloaded whole, videos included)")
    p_fix.add_argument("--dry-run", action="store_true", help="say what would change; write no copy")
    p_fix.add_argument("--json", nargs="?", const="-", default=None, help="write JSON summary (to PATH, or stdout)")
    p_fix.set_defaults(func=_fix)

    p_synth = sub.add_parser("synth", help="write a synthetic demo dataset (optionally with injected defects)")
    p_synth.add_argument("path")
    p_synth.add_argument("--episodes", type=int, default=24)
    p_synth.add_argument("--defects", default="", help="comma-separated defect names")
    p_synth.set_defaults(func=_synth)

    p_mcp = sub.add_parser("mcp", help="start the MCP server on stdio (the fine-tune copilot)")
    p_mcp.set_defaults(func=_mcp)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
