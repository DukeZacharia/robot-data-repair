"""Scan for command jumps, with all arm joints combined and the gripper on its own.

python scripts/scan_combined.py original/vials report/combined-before.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ARM_LIMIT = 12      # nothing in this dataset falls between 11.6 and 14.3
GRIPPER_LIMIT = 20  # next biggest gripper step after the two flagged ones is 17.5


def load(root):
    info = json.loads((Path(root) / "meta/info.json").read_text())
    names = info["features"]["action"]["names"]
    if isinstance(names, dict):
        names = next(iter(names.values()))
    files = sorted((Path(root) / "data").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files])
    episodes = {}
    for ep, g in df.groupby("episode_index"):
        g = g.sort_values("frame_index")
        episodes[int(ep)] = (np.stack(g["action"]).astype(float), np.stack(g["observation.state"]).astype(float))
    return names, episodes


def find_jumps(names, episodes):
    arm = [j for j, n in enumerate(names) if "gripper" not in n]
    grip = [j for j, n in enumerate(names) if "gripper" in n]
    rows = []
    for ep, (action, _) in episodes.items():
        step = np.diff(action, axis=0)
        size = np.linalg.norm(step[:, arm], axis=1)
        for i in np.where(size > ARM_LIMIT)[0]:
            top = arm[int(np.abs(step[i, arm]).argmax())]
            rows.append((ep, i + 1, "arm", round(size[i], 1), names[top], round(step[i, top], 1)))
        for i, j in zip(*np.where(np.abs(step[:, grip]) > GRIPPER_LIMIT)):
            rows.append((ep, i + 1, "gripper", round(abs(step[i, grip[j]]), 1), names[grip[j]], round(step[i, grip[j]], 1)))
    return pd.DataFrame(rows, columns=["episode", "frame", "kind", "size", "biggest_joint", "joint_change"])


if __name__ == "__main__":
    names, episodes = load(sys.argv[1])
    jumps = find_jumps(names, episodes)
    frames = sum(len(a) for a, _ in episodes.values())
    arm = jumps[jumps.kind == "arm"]
    print(f"{len(episodes)} episodes, {frames} frames")
    print(f"arm jumps over {ARM_LIMIT}: {len(arm)} in {arm.episode.nunique()} episodes")
    print(f"gripper jumps over {GRIPPER_LIMIT}: {(jumps.kind == 'gripper').sum()}")
    if len(jumps):
        print(jumps.to_string(index=False))
    if len(sys.argv) > 2:
        jumps.to_csv(sys.argv[2], index=False)
