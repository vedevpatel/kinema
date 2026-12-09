# Changelog

## 0.2.1

- MCAP: rigs that publish per-arm measured and desired joint states under mirrored left/right topics now load: both arms join into one state and one action vector, desired-state topics count as the command, and effort, wrench, pose and gripper topics are no longer mistaken for the joint state. Found on a real public dual-arm MCAP; test added.

## 0.2.0

- HDF5 (robomimic, ALOHA/ACT) and MCAP (JSON, ROS 1, ROS 2, protobuf) readers. Sources convert to a temporary LeRobot layout and every check runs unchanged. Install with `pip install "kinema[formats]"`.
- MCAP: joint-type topics are preferred, the chosen state and action topics are printed, and a command older than max(0.5 s, 5 command periods) is no longer held.
- Gate Action: evidence clips as a workflow artifact, an in-place pull request comment, automatic install of the format readers, one install per job.
- Clear errors for ragged or misaligned HDF5 and MCAP input; conversion honors `--max-episodes`.
