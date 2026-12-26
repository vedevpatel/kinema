"""LeRobot 0.7.1: what the rows of a segment exactly one frame short return."""
import json, sys, importlib.metadata as md
import av, numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
repo, rev, cam, eps, backend = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(',')], sys.argv[5]
ds = LeRobotDataset(repo, revision=rev, episodes=sorted({x for e in eps for x in (e, e+1)}), video_backend=backend)
col = [int(v) for v in ds.hf_dataset["episode_index"]]
fps = ds.meta.fps
for e in eps:
    m = ds.meta.episodes[e]
    rows = [i for i, v in enumerate(col) if v == e]; nxt = [i for i, v in enumerate(col) if v == e + 1]
    start, end = m[f"videos/{cam}/from_timestamp"], m[f"videos/{cam}/to_timestamp"]
    path = ds.root / ds.meta.get_video_file_path(e, cam)
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        pts = np.sort([float(p.pts * s.time_base) for p in c.demux(s) if p.pts is not None and p.size])
    real = int(((pts >= start - .5/fps) & (pts < end - .5/fps)).sum())
    out = []
    for k in (0, len(rows)//2, len(rows)-2, len(rows)-1):
        try:
            item = ds[rows[k]]
            rec = {"row": k}
            if k == len(rows)-1 and nxt:
                first = ds[nxt[0]][cam]
                rec["identical_to_next_episode_first"] = bool((first == item[cam]).all())
                prev = ds[rows[k-1]][cam]
                rec["mae_vs_own_prev"] = round(float((prev - item[cam]).abs().mean())*255, 2)
                rec["mae_prev_step"] = round(float((ds[rows[k-2]][cam] - prev).abs().mean())*255, 2)
        except Exception as ex:
            rec = {"row": k, "error": f"{type(ex).__name__}: {str(ex)[:200]}"}
        out.append(rec)
    print(json.dumps({"backend": backend, "episode": e, "rows": len(rows), "segment_frames": round((end-start)*fps), "frames_in_file": real, "lookups": out}), flush=True)
