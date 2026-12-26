"""Ask the installed LeRobot loader for the last rows of short video segments."""
import json, sys, importlib.metadata as md
import av, numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

SETS = {
 "mv": ("mvdelibas/tr-lerobot-v1", "be24e464d8a1e9d5a7365ecfba4bd81b230277c8", [1525,1550,1624,1648], "observation.images.ust"),
 "rt": ("wenboluu/robotwin2-clean50-lerobot-v30-wrist-virtual", "7935a48da9cdbe7b8e10a563609a62bed6d169a2", [763,2037], "observation.images.cam_high"),
 "lt": ("little-tiger/lerobot_fmbsim_part02_combi", "188011972c9f3c3edb5c05ede348ae1255578217", [80,83,101], None),
}
key, backend = sys.argv[1], sys.argv[2]
repo, rev, eps, only = SETS[key]
ds = LeRobotDataset(repo, revision=rev, episodes=sorted({x for e in eps for x in (e, e+1)}), video_backend=backend)
epcol = [int(v) for v in ds.hf_dataset["episode_index"]]
fps = ds.meta.fps
out = {"repo": repo, "revision": rev, "backend": backend, "tolerance_s": ds.tolerance_s,
       "versions": {p: md.version(p) for p in ("lerobot","torch","torchcodec","av")}, "cases": []}

def decode_window(path, t0, t1):
    frames = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(int(max(t0 - 1, 0) / s.time_base), stream=s, backward=True)
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            if t > t1: break
            if t >= t0: frames.append((t, f.to_ndarray(format="rgb24").astype(np.float32)))
    return frames

for e in eps:
    meta = ds.meta.episodes[e]
    rows = [i for i, v in enumerate(epcol) if v == e]
    nxt = [i for i, v in enumerate(epcol) if v == e + 1]
    cams = [only] if only else ds.meta.video_keys
    for cam in cams:
        p = f"videos/{cam}/"
        start, end = meta[p+"from_timestamp"], meta[p+"to_timestamp"]
        short = len(rows) - round((end - start) * fps)
        if short <= 0: continue
        path = ds.root / ds.meta.get_video_file_path(e, cam)
        window = decode_window(path, end - (short + 4) / fps, end + (short + 4) / fps)
        case = {"episode": e, "camera": cam, "rows": len(rows), "segment_frames": round((end-start)*fps),
                "segment": [start, end], "lookups": []}
        for k in range(len(rows) - short - 2, len(rows)):
            rec = {"row": k}
            try:
                item = ds[rows[k]]
                assert int(item["episode_index"]) == e and int(item["frame_index"]) == k
                got = item[cam].numpy().transpose(1,2,0) * 255
                requested = start + float(item["timestamp"])
                j = min(range(len(window)), key=lambda n: abs(window[n][0]-requested))
                own = [f for t, f in window if t < end - 0.5/fps][-1]
                rec.update(requested_s=round(requested, 4), frame_pts_s=round(window[j][0], 4),
                           request_to_frame_s=round(abs(window[j][0]-requested), 6),
                           mae_to_that_frame=round(float(np.abs(got - window[j][1]).mean()), 3),
                           mae_to_own_last_frame=round(float(np.abs(got - own).mean()), 3),
                           from_next_episode=bool(window[j][0] >= end - 0.5/fps))
                if rec["from_next_episode"] and nxt:
                    off = int(round((window[j][0] - end) * fps))
                    nf = ds[nxt[off]]
                    rec["next_episode_row"] = off
                    rec["identical_to_next_episode_row"] = bool((nf[cam] == item[cam]).all())
            except Exception as ex:
                rec["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
            case["lookups"].append(rec)
        out["cases"].append(case)
        bad = [r for r in case["lookups"] if r.get("from_next_episode")]
        print(e, cam.split('.')[-1], "rows", len(rows), "short", short, "| next-ep", len(bad), "| identical", sum(bool(r.get("identical_to_next_episode_row")) for r in bad),
              "| max dt", max((r.get("request_to_frame_s",0) for r in case["lookups"])), "| max mae", max(r.get("mae_to_that_frame",0) for r in case["lookups"]),
              "| next-vs-own-last mae", [r["mae_to_own_last_frame"] for r in bad], "| errors", [r["error"][:120] for r in case["lookups"] if "error" in r], flush=True)
json.dump(out, open(f"{key}-{backend}-{md.version('lerobot')}.json", "w"), indent=1)
