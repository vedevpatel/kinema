# Changelog

## 0.2.0

- HDF5 (robomimic, ALOHA/ACT) and MCAP (JSON, ROS 1, ROS 2, protobuf) readers. Sources convert to a temporary LeRobot layout and every check runs unchanged. Install with `pip install "kinema[formats]"`.
- MCAP: joint-type topics are preferred, the chosen state and action topics are printed, and a command older than max(0.5 s, 5 command periods) is no longer held.
- Gate Action: evidence clips as a workflow artifact, an in-place pull request comment, automatic install of the format readers, one install per job.
- Clear errors for ragged or misaligned HDF5 and MCAP input; conversion honors `--max-episodes`.
