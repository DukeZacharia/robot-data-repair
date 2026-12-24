"""Check the cut copy against the original, frame by frame.

python scripts/check_cut.py original/vials fixed/vials_cut
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from scan_combined import find_jumps, load

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
cut_map = pd.read_csv("report/cut-map.csv")
names, before = load(src)
_, after = load(dst)

wrong = 0
for r in cut_map.itertuples():
    for x, y in zip(before[r.original_episode], after[r.new_episode]):
        wrong += not np.array_equal(x[r.first_frame:r.last_frame + 1], y)
print("episodes whose commands or arm positions differ from the original:", wrong)

ds = LeRobotDataset("local/vials_cut", root=dst)
print(f"LeRobot loads it: {ds.num_episodes} episodes, {len(ds)} frames")

# compare images across every new episode, loading both datasets the same way
original = LeRobotDataset("local/vials", root=src)
new_start = ds.meta.episodes["dataset_from_index"]
old_start = original.meta.episodes["dataset_from_index"]
checked = different = 0
for r in cut_map.itertuples():
    for i in (0, 1, r.frames // 3, r.frames // 2, r.frames - 2, r.frames - 1):
        x = ds[new_start[r.new_episode] + i]
        y = original[old_start[r.original_episode] + r.first_frame + i]
        for cam in ds.meta.video_keys:
            checked += 1
            different += not torch.equal(x[cam], y[cam])
print(f"images compared: {checked}, different: {different}")

left = find_jumps(names, after)
print("arm jumps left:", (left.kind == "arm").sum(), "| gripper jumps left:", (left.kind == "gripper").sum())
