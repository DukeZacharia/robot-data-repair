"""Cut the arm jumps out and keep the rest of each recording.

From the jump until the arm has caught up, the frames are dropped. What is left
before and after becomes its own episode. The video files are copied as they are,
each episode just points to its part of the video.

python scripts/cut_jumps.py original/vials fixed/vials_cut
"""
import json
import shutil
import sys
from pathlib import Path

import av
import datasets
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import (
    aggregate_stats, auto_downsample_height_width, compute_episode_stats, get_feature_stats, sample_indices,
)
from lerobot.datasets.io_utils import write_stats

from scan_combined import find_jumps, load

CAUGHT_UP = 8.0   # arm-to-command distance, 95% of all frames are at or under this
MIN_FRAMES = 30   # drop leftovers shorter than one second

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    sys.exit(f"{dst} already exists")

info = json.loads((src / "meta/info.json").read_text())
fps, features = info["fps"], info["features"]
names, episodes = load(src)
arm = [j for j, n in enumerate(names) if "gripper" not in n]
jumps = find_jumps(names, episodes)
jumps = jumps[jumps.kind == "arm"]
data = pd.concat([pd.read_parquet(f) for f in sorted((src / "data").rglob("*.parquet"))])
meta = pd.concat([pd.read_parquet(f) for f in sorted((src / "meta/episodes").rglob("*.parquet"))])
meta = meta.set_index("episode_index", drop=False)
videos = [k for k, f in features.items() if f["dtype"] == "video"]


def parts(ep):
    action, state = episodes[ep]
    gap = np.linalg.norm((action - state)[:, arm], axis=1)
    start, out = 0, []
    for f in sorted(jumps[jumps.episode == ep].frame):
        out.append((start, int(f)))
        ok = np.where(gap[f:] <= CAUGHT_UP)[0]
        start = int(f + ok[0]) if len(ok) else len(action)
    out.append((start, len(action)))
    return [(a, b) for a, b in out if b - a >= MIN_FRAMES]


def video_stats(path, first, length):
    want = {first + i for i in sample_indices(length)}
    images = []
    with av.open(str(path)) as c:
        for i, frame in enumerate(c.decode(video=0)):
            if i in want:
                images.append(auto_downsample_height_width(frame.to_ndarray(format="rgb24").transpose(2, 0, 1)))
            if i >= max(want):
                break
    s = get_feature_stats(np.stack(images), axis=(0, 2, 3), keepdims=True)
    s = {k: v if k == "count" else np.squeeze(v / 255.0, axis=0) for k, v in s.items()}
    s["count"] = np.array([length])
    return s


tables, rows, all_stats, log, total = [], [], [], [], 0
for ep in sorted(episodes):
    whole = data[data.episode_index == ep].sort_values("frame_index")
    for a, b in parts(ep):
        n, new = b - a, len(rows)
        t = whole.iloc[a:b].copy()
        t["frame_index"] = np.arange(n)
        t["timestamp"] = (np.arange(n) / fps).astype(np.float32)
        t["episode_index"] = new
        t["index"] = np.arange(total, total + n)
        row = meta.loc[ep].to_dict()
        row.update({"episode_index": new, "length": n, "data/chunk_index": 0, "data/file_index": 0,
                    "dataset_from_index": total, "dataset_to_index": total + n,
                    "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0})
        arrays = {k: np.stack(t[k]) for k, f in features.items() if f["dtype"] != "video"}
        stats = compute_episode_stats(arrays, features)
        for v in videos:
            offset = meta.loc[ep][f"videos/{v}/from_timestamp"]
            row[f"videos/{v}/from_timestamp"] = offset + a / fps
            row[f"videos/{v}/to_timestamp"] = offset + b / fps
            path = src / info["video_path"].format(video_key=v, chunk_index=int(row[f"videos/{v}/chunk_index"]),
                                                  file_index=int(row[f"videos/{v}/file_index"]))
            stats[v] = video_stats(path, round(offset * fps) + a, n)
        for k, s in stats.items():
            for name, value in s.items():
                row[f"stats/{k}/{name}"] = np.asarray(value).tolist()
        tables.append(t); rows.append(row); all_stats.append(stats)
        log.append((new, ep, a, b - 1, n))
        total += n

(dst / "data/chunk-000").mkdir(parents=True)
(dst / "meta/episodes/chunk-000").mkdir(parents=True)
shutil.copytree(src / "videos", dst / "videos")
shutil.copy(src / "meta/tasks.parquet", dst / "meta/tasks.parquet")
table = pd.concat(tables)
hf = datasets.Features.from_arrow_schema(pq.read_schema(next((src / "data").rglob("*.parquet"))))
datasets.Dataset.from_dict({k: table[k].tolist() for k in hf}, features=hf).to_parquet(str(dst / "data/chunk-000/file-000.parquet"))
datasets.Dataset.from_list([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in rows]
                           ).to_parquet(str(dst / "meta/episodes/chunk-000/file-000.parquet"))
info.update(total_episodes=len(rows), total_frames=total, splits={"train": f"0:{len(rows)}"})
(dst / "meta/info.json").write_text(json.dumps(info, indent=4))
write_stats(aggregate_stats(all_stats), dst)
pd.DataFrame(log, columns=["new_episode", "original_episode", "first_frame", "last_frame", "frames"]).to_csv(
    "report/cut-map.csv", index=False)
print(f"{len(episodes)} -> {len(rows)} episodes, {len(data)} -> {total} frames ({100 * (len(data) - total) / len(data):.1f}% cut)")
