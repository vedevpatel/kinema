# Real-data sweep: checking the checks on public datasets

A pass over public robot datasets in every supported format, reading the raw
data behind every WARN and FAIL to catch false positives. Ran 2026-12-08 with
kinema 0.2.1 (`pip install "kinema[formats]"`).

| dataset | format | score | warnings reviewed | verdict after raw-data review |
|---|---|---|---|---|
| robomimic lift | HDF5 | 88 | action-saturation, outlier-episodes | true positive: 9.3% of dim-2 commands during motion are pinned at exactly the max, confirmed in the raw actions |
| lerobot/pusht | LeRobot v3 | 100 | none | clean |
| lerobot/svla_so100_sorting | LeRobot v3 | 84 | idle-segments, stuck-actuator, outlier-episodes | true positive: episodes 8 and 23 are frozen-arm recordings (ep 23: 51 frames, zero movement on every joint), confirmed in the raw parquet |
| lerobot/svla_so100_pickplace | LeRobot v3 | 88 | idle-segments, action-saturation | true positive: 3 episodes start with 2-2.8 s of stillness; the elbow is pinned at exactly its joint limit (74.6191 deg) during motion, confirmed in the raw parquet |
| lerobot/aloha_sim_insertion_scripted | LeRobot v3 | 90 | stuck-actuator | true positive: in episode 37, right-arm joints 7, 10 and 12 move 1-9% of their normal range while the rest of the arm moves 0.2-1.6 rad |
| danielkha/VLA_pick_and_place (dual-arm Franka) | MCAP, ROS 2 | 80 | timestamp-grid, nan-and-normalization | true positive: real 1 kHz broadcaster jitter (29 gaps totaling 6 ms); the left arm's measured and desired joints are frozen for the whole demo, confirmed against the raw MCAP |
| lerobot/svla_so100_stacking | LeRobot v3 | 78 | idle-segments, stuck-actuator, outlier-episodes | true positive: episodes 37, 38 and 55 are frozen on every joint (14-141 frames, zero movement); ep 39 has 4 of 6 joints frozen, confirmed in the raw parquet |
| RobotisAI evButtonPush (3 sets) | MCAP, ROS 2 | 84, 80, 84 | none new | unchanged |
| RoboTwin unified (partial: first 4 data shards, 500-episode sample) | LeRobot v3 | 82 | stuck-actuator, action-saturation, duplicate-and-leakage | true positive: in 107/500 sampled episodes the entire left arm is exactly constant (state and action range 0.0) - single-arm recordings in a dual-arm dataset; the saturation finding is the left_shoulder action dim (dim 1) pinned at exactly its min for 32.0% of commands during motion, confirmed in the raw actions; the right gripper also sits at its min about 46% and max about 39% of the time in those episodes (binary gripper); episodes 567 and 597 share 18 exact 8-frame action windows (max abs diff 0.0), replayed scripted primitives - all confirmed in the raw parquet |
| IPEC-COMMUNITY/bc_z_lerobot (partial: first 50 episodes) | LeRobot v2.0 | 84 | idle-segments, stuck-actuator | true positive: episode 6 is motionless for 94% of its frame transitions (the check flags 82% idle on >= 2 s runs); the gripper dim is exactly constant in the flagged episodes, confirmed in the raw parquet. v2.0 (one parquet per episode, jsonl metadata) loads and audits fine |

## What the sweep found

- No false positives. Every WARN or FAIL held up when read against the raw
  data.
- One real reader bug, fixed in 0.2.1: the MCAP reader could not load rigs
  that publish per-arm measured and desired joint states under mirrored
  left/right topics. The fix joins both arms into one state and one action
  vector and no longer mistakes effort, wrench, pose or gripper topics for
  the joint state.

## Scope

Twelve sources across HDF5, MCAP (ROS 2) and LeRobot v2.0/v3. This is a
review of
what the checks flag, not a detection-rate study: it says nothing about
defects the checks miss. Sampled and partial audits are marked as such in
the table. ROS 1 and protobuf MCAP encodings are tested on
synthetic files only; no public dataset with joint data in those encodings
was found.

Two runs used partial downloads (metadata plus the first data shards, no
videos). The RoboTwin sample used --max-episodes 500 (loading all 3.1M
downloaded frames exceeds a 2 GB sandbox even with the frame budget spilling
to disk; the sampled audit is the tool's supported answer, and its
episode-file-pointers check verified the four local shards against the
catalogue). One wording note: the tool's own finding text says episodes 567
and 597 share 14 identical 8-frame stretches; the table's 18 counts
overlapping windows in the raw actions.
