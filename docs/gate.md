# kinema gate (CI)

Fail a pull request when a robot-learning dataset gets worse: a new FAIL or a
health-score drop versus a committed baseline, from a bounded, deterministic
audit that runs in minutes.

## How it works

`kinema gate` audits a deterministic sample (spread over sorted episode ids,
no randomness), compares the per-check verdicts and health score against a
committed baseline file, and exits nonzero only on regression:

- **new FAILs** - a check that FAILs now and was not FAIL in the baseline,
- **score drop** beyond `--score-tolerance` points,
- **lost coverage** - a check that ran for the baseline cannot run now (a
  column was removed, the check crashed, no frame decoded, local video files
  are gone), or action columns appear that the audit cannot read,
- optionally (`--fail-on-new-warn`) new WARNs and severity regressions to WARN or worse (PASS to INFO does not count).

Inherited defects are reported but never fail the run: a gate that fails on
pre-existing state gets uninstalled. For the same reason a check the baseline
also skipped never fails the run, and neither do optional checks: video decoding
that was not requested, no reward field, or Hub videos that were not fetched.

If you removed something on purpose, re-record the baseline, or pass
`--allow-unchecked` (action input `allow-unchecked`). A baseline recorded from
a partial audit prints a warning, because later runs cannot fail for what it
never checked. Baselines recorded before this rule keep working; they do not
track unreadable action columns until re-recorded.

Determinism: the same dataset revision at the same `--max-episodes` audits
the same episodes every run. If the dataset's content changes between runs
the sample can shift; pin a revision (`owner/name@commit`) when that matters.
Engine upgrades are handled by pinning: the action installs kinema from the
exact git ref the action itself is pinned to, so a gate never silently
changes standards. Re-record the baseline when you deliberately bump the ref.

## Quick start

1. Record a baseline on your main branch and commit it:

   ```bash
   pip install kinema
   kinema gate path/to/dataset --write-baseline .kinema-gate-baseline.json
   git add .kinema-gate-baseline.json && git commit -m "kinema gate baseline"
   ```

2. Add the action to your PR workflow:

   ```yaml
   name: dataset gate
   on: pull_request
   jobs:
     kinema:
       runs-on: ubuntu-latest
       steps:
         - uses: actions/checkout@v4
         - uses: actions/setup-python@v5
           with:
             python-version: "3.12"
         - uses: vedevpatel/kinema/gate@main
           with:
             dataset: path/to/dataset
   ```

   The run writes a summary into the job's step summary and a
   `gate_result.json` in the working directory (upload it as an artifact if
   you want the full report). No special token permissions are needed.

3. When a dataset change is intentional (you fixed data, or you deliberately
   bumped the action ref and standards changed), re-record the baseline:

   ```bash
   kinema gate path/to/dataset --write-baseline .kinema-gate-baseline.json
   ```

## Inputs

| input | default | meaning |
| --- | --- | --- |
| `dataset` | (required) | local path, .zip, or Hub repo id (`owner/name`, optionally `@revision`) |
| `baseline` | `.kinema-gate-baseline.json` | committed baseline to compare against |
| `max-episodes` | `50` | deterministic sample size |
| `score-tolerance` | `0` | allowed score drop |
| `allow-unchecked` | `false` | pass even when something the baseline checked cannot be checked now |
| `extras` | `auto` | kinema extras to install; `auto` adds the HDF5 and MCAP readers when the dataset path holds such files, `none` installs no extras |
| `video` | `false` | decode video as well (adds the `video` extra); re-record the baseline when you turn it on |
| `clips` | `false` | cut short evidence clips of flagged episodes (local datasets with video) and upload them as an artifact named `kinema-gate-clips-<job>-<matrix index>-<id>` (see the `artifact-name` output) |
| `pr-comment` | `false` | post the gate summary as one pull request comment, updated in place (workflow needs `permissions: pull-requests: write`; the comment is found and updated only when authored by `github-actions[bot]`, so a custom token posts a new comment instead) |
| `fail-on-new-warn` | `false` | also fail on new WARNs / regressions to WARN or worse |
| `policy` | | target policy for policy-specific checks |

## CLI use without the action

```bash
kinema gate DATASET --baseline .kinema-gate-baseline.json \
    --markdown gate_summary.md --json gate_result.json
```

Exit codes: 0 pass (or baseline recorded / no baseline given), 1 regression,
2 usage or load error.

## Scope and limits

- The gate audits a sample (default 50 episodes). Verdicts from small samples
  can flip as the sample grows; the comparison is against a baseline measured
  with the same sample size, which is what keeps the gate stable. For a
  conclusive verdict run a full `kinema check`.
- Video checks are off by default, so black or frozen footage is not seen
  unless you set the action's `video: "true"` (or pass `--video`). They need
  the `video` extra, and for a Hub dataset they download the sampled video
  files, which can be large.
- The gate never repairs or modifies anything. It audits and compares only.
