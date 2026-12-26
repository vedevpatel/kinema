"""One frame past the last frame of a real MP4: does LeRobot's decoder raise?

Uses a file probe.py mv has already downloaded."""
import glob
import os

import av
from lerobot.datasets.video_utils import decode_video_frames

path = sorted(glob.glob(os.path.expanduser(
    "~/.cache/huggingface/**/videos/observation.images.ust/chunk-000/file-001.mp4"),
    recursive=True))[0]
with av.open(path) as c:
    s = c.streams.video[0]
    last = max(float(p.pts * s.time_base) for p in c.demux(s) if p.pts is not None)
    fps = float(s.average_rate)
for backend in ("torchcodec", "pyav"):
    try:
        frames = decode_video_frames(path, [last + 1 / fps], 1e-4, backend)
        print(backend, "returned", tuple(frames.shape))
    except Exception as e:  # noqa: BLE001 - the exception type is the result
        print(backend, "raised", type(e).__name__)
