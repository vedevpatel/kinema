# Changelog

## Unreleased

- New `blank-video` check (with `--video`): FAILs a camera that is black for a whole episode, frozen while the robot moves, or has an undecodable video file; WARNs on partial cases. Frozen footage used to pass.
- MCAP: `JointTrajectory` command topics now keep their `joint_names`. They were dropped, so joints listed in another order than the state were compared with the wrong joint, and action checks that pair by name did not run on two-arm recordings.
- GitHub Action: a second gate step in one job no longer reports the first one's summary, result or clips when its own run errors; the `passed` output is now lower-case as documented; a missing baseline raises a visible warning.
- GitHub Action: new `video` input (default `false`) so the gate can decode video at all.

## 0.4.0

- New `kinema fix DATASET --output DIR`: recomputes stale or wrong normalization stats (`meta/stats.json` and per-episode stats) from the frame data into a copy. The original is never edited; `--dry-run` only reports. LeRobot v2.1 and v3.0; image and video stats are kept as stored.
- MCAP: files that publish the same joints in a different order are lined up by name. Their columns used to be mixed between episodes with a score of 100. Files whose joint names differ are now refused.
- RLDS: a TFRecord split whose files are smaller than `dataset_info.json` declares now FAILs (larger is a WARN). A shard cut to 1 byte used to pass.
- RLDS: a second-bucket copy that holds only metadata is no longer a mirror-drift WARN.
- Gate: `--fail-on-new-warn` no longer fails on a PASS to INFO change.
- Reports no longer print 300-digit ratios for a zero stored std, or "0% of a period" for a timestamp fault that is not about spacing.
- Report JSON adds `frames_without_command` and `checks_not_run`. With a newly recorded gate baseline that had 5% or fewer MCAP frames left out, a later run that leaves out more now fails.
- Board: a broken fallback download no longer leaves a partial file that reads as unreadable.
- `timestamp-grid` now says the declared fps is wrong when an episode is evenly stamped at another rate (it used to read as "off the grid"). On a sampled v3.0 audit it also counts, from the metadata, every episode whose video segments fit that rate (lerobot/FineART: 597 episodes at 90 Hz, declared 30).
- `calibration-drift` no longer compares position with a two-value open/close command that the joint follows at one end and stops short of at the other, which FAILed hands that work. A two-value command offset equally at both ends is still reported.
- `stuck-actuator` now reports a follower joint that never moves when joint names are generic (every HDF5 source), as long as most other joints follow their commands. A joint stuck in only some episodes is also found.
- Capped HDF5 / MCAP audits are marked as a loaded subset. MCAP frames left out for lack of a fresh command are counted, and above 5% the report is partial. Running only some checks (MCP `run_checks`) is partial too.
- `dropped-frames` now FAILs a video segment or file that is exactly one frame short. It used to allow one, though LeRobot returns the next episode's first frame for that last row with no error. Rows stamped slightly faster than the declared fps, whose last lookup still lands inside the segment, are not flagged.

## 0.3.0

- Gate: now fails when a check that ran for the baseline cannot run now (removed column, crash, nothing decodable, missing local videos, new unreadable action columns). `--allow-unchecked` turns this off; recording a baseline from a partial audit warns.
- `dropped-frames` says what a short video segment does in LeRobot: the next episode's frames come back with no error, or the lookup fails when no episode follows in the file. It used to say the lookups fail.
- Datasets that split the command into `action.left_arm`, `actions.joint_position` and similar parts now get the action checks on their arm and gripper commands. While any other action column stays unread, the report remains partial.
- `dropped-frames` counts the frames in MP4s that are on disk: a truncated video now FAILs, as does an empty or unreadable one.
- A report whose checks could not look at the data (no `action` column, a crashed check, no decodable video frame) is now "partial, not ranked" instead of showing a score such as 100. Report JSON adds `partial` and `unchecked`.
- `dropped-frames` no longer calls a video segment short or long when the rows are stamped at a different rate than the declared fps and the segment spans the same time.
- `calibration-drift` gives no verdict on a barely commanded channel that sits next to its command.
- `stats-drift` no longer scores a protective 0.001 std floor on a near-constant channel as drift.
- Large audits use less memory: mapped frame pages are released and big duplicate-window indexes go to temporary files on disk (the README says how much space to allow). If that index fails, `kinema check` exits nonzero and still reports what it could compute.

## 0.2.1

- MCAP: rigs that publish per-arm measured and desired joint states under mirrored left/right topics now load: both arms join into one state and one action vector, desired-state topics count as the command, and effort, wrench, pose and gripper topics are no longer mistaken for the joint state. Found on a real public dual-arm MCAP; test added.

## 0.2.0

- HDF5 (robomimic, ALOHA/ACT) and MCAP (JSON, ROS 1, ROS 2, protobuf) readers. Sources convert to a temporary LeRobot layout and every check runs unchanged. Install with `pip install "kinema[formats]"`.
- MCAP: joint-type topics are preferred, the chosen state and action topics are printed, and a command older than max(0.5 s, 5 command periods) is no longer held.
- Gate Action: evidence clips as a workflow artifact, an in-place pull request comment, automatic install of the format readers, one install per job.
- Clear errors for ragged or misaligned HDF5 and MCAP input; conversion honors `--max-episodes`.
