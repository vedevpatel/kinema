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

## What the sweep found

- No false positives. Every WARN or FAIL held up when read against the raw
  data.
- One real reader bug, fixed in 0.2.1: the MCAP reader could not load rigs
  that publish per-arm measured and desired joint states under mirrored
  left/right topics. The fix joins both arms into one state and one action
  vector and no longer mistakes effort, wrench, pose or gripper topics for
  the joint state.

## Scope

Ten sources across HDF5, MCAP (ROS 2) and LeRobot v3. This is a review of
what the checks flag, not a detection-rate study: it says nothing about
defects the checks miss. ROS 1 and protobuf MCAP encodings are tested on
synthetic files only; no public dataset with joint data in those encodings
was found.
