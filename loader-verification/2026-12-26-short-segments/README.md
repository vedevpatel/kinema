# What LeRobot does past a short video segment, 2026-12-26

Question: the audit found episodes whose v3.0 video segment holds fewer frames
than the episode has rows. Does loading the last rows fail, or not?

Answer for the cases tried: it does not fail. `LeRobotDataset[i]` returns
frames of the next episode in the same MP4, pixel-identical to what it returns
for that episode's first rows, with no error or warning (default tolerance_s
1e-4).

| Dataset (pinned in probe.py) | Episodes | LeRobot / backend |
| --- | --- | --- |
| mvdelibas/tr-lerobot-v1, ust | 1525, 1550, 1624, 1648 | 0.7.1 torchcodec, 0.7.1 pyav, 0.5.1 torchcodec |
| wenboluu/robotwin2-clean50-lerobot-v30-wrist-virtual, cam_high | 763, 2037 | 0.7.1 torchcodec |
| little-tiger/lerobot_fmbsim_part02_combi, all short cameras | 80, 83, 101 | 0.7.1 torchcodec |

In each case the number of rows returning next-episode frames equals the
segment shortfall (2 to 10).

`end_of_file.py` asks the decoder (LeRobot 0.7.1) for one frame past the end of
a real file: torchcodec raises IndexError, pyav raises FrameTimestampError.
That is the decoder call, not a full dataset item; none of the audited
episodes is last in its file.

Not tested: whether rows before the segment end are also shifted, other
LeRobot releases, and any effect on training.

## Exactly one frame short

`one_frame.py`, mvdelibas/tr-lerobot-v1 (revision in probe.py), camera ust,
episodes 1259, 1462 and 1468, LeRobot 0.7.1: each segment holds one frame
fewer than the episode has rows, and the frames counted in the MP4 agree.
With both torchcodec and pyav the last row returns the next episode's first
frame, pixel-identical, with no error.

    python one_frame.py mvdelibas/tr-lerobot-v1 be24e464d8a1e9d5a7365ecfba4bd81b230277c8 observation.images.ust 1259,1462,1468 torchcodec

Run: `python probe.py {mv|rt|lt} {torchcodec|pyav}` with
`lerobot[dataset]==0.7.1 torch==2.10.0 torchcodec==0.10.0 av==15.1.0`.
