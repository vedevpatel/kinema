# How kinema's checks are validated

This page says what has been measured about the checks, how to reproduce it, and what it does not show.

## 1. Planted-defect controls

`kinema.fixtures.synth` builds a small LeRobot v3 dataset and can plant one named defect in it. For each defect, the matrix below builds the dataset with 5 seeds, runs every check, and records which checks react. A check reacts when it reports WARN or FAIL on the defective dataset but not on the clean control built with the same seed. The clean controls also give the false-alarm rate.

| planted defect | runs where a check reacted | checks that reacted | score, clean mean to defect mean |
|---|---|---|---|
| stats-drift | 5/5 | `stats-drift` (5/5) | 100 to 94 |
| constant-dim-f32-stats | 5/5 | `stuck-actuator` (5/5), `nan-and-normalization` (5/5) | 100 to 80 |
| f32-naive-episode-stats | 5/5 | `stats-f32-fingerprint` (5/5) | 100 to 100 |
| timestamp-grid | 5/5 | `timestamp-grid` (5/5) | 100 to 75 |
| dropped-frames | 5/5 | `timestamp-grid` (5/5), `dropped-frames` (5/5) | 100 to 65 |
| calibration-drift | 5/5 | `calibration-drift` (5/5) | 100 to 75 |
| idle-segments | 5/5 | `idle-segments` (5/5) | 100 to 94 |
| stuck-actuator | 5/5 | `stuck-actuator` (5/5) | 100 to 90 |
| action-saturation | 5/5 | `action-saturation` (5/5) | 100 to 94 |
| nan | 5/5 | `nan-and-normalization` (5/5) | 100 to 75 |
| duplicates | 5/5 | `duplicate-and-leakage` (5/5) | 100 to 98 |
| outlier-episodes | 5/5 | `outlier-episodes` (5/5) | 100 to 94 |
| deployment | 5/5 | `deployment-readiness` (5/5) | 100 to 90 |
| stale-file-pointer | 5/5 | `episode-file-pointers` (5/5) | 100 to 92 |
| missing-video-file | 5/5 | `video-file-pointers` (5/5) | 100 to 92 |

Clean controls: 5 seeds, 0 with at least one WARN or FAIL.

Reproduce it:

```
pip install "kinema[formats]"
python scripts/validation_matrix.py --seeds 5   # run from a source checkout; the script is not in the wheel
```

How to read it. Each row is a defect planted on purpose, so a reaction shows the check can see that defect when it is built this way. Two details follow from how the checks are designed. The stored-stats fingerprint reports at INFO by design (it describes provenance and never warns), so that row counts INFO as a reaction. The deployment check only runs when a target policy is named, so that row runs with `--policy pi0`.

## 2. Metamorphic invariance

`tests/test_invariance.py` re-expresses each synthetic dataset without changing its quality (an affine change of units or encoder zero, reordering or reversing the episodes, keeping a subset; see `src/kinema/probes.py`) and requires every check's verdict to stay put. It runs offline on every push. It exists because earlier false positives came from thresholds meeting data at a different scale, which these probes expose.

## 3. Real-data review

Before a check change merges, it is run on the pinned calibration datasets and a random sample of public board datasets, and every new finding is read against the raw data. The per-check notes in `docs/checks.md` record those runs, including the false positives that were found and the rule changes that removed them.

## 4. Converted formats

HDF5 and MCAP sources are converted to a temporary LeRobot layout and then audited with the same checks. Converted data carries no video, task text or task labels, so checks that need them have nothing to check. For MCAP, the chosen state and action topics are printed with every run so the audited streams are visible.

## What this does not show

- The controls show that checks fire on defects built into small synthetic data. They do not give a detection rate on real datasets, where defects are rarer, subtler and mixed with ordinary variation.
- A finding means the data matches a pattern known to cause trouble. It is not a measurement of how much a defect hurts a trained policy. The harm study (`docs/harm-study.md`) is a limited model check and makes no claim about rollout success.
- The clean controls are synthetic. A 0/5 false-alarm rate on them says nothing about the false-alarm rate on a given real dataset; section 3 is where that is tracked.
