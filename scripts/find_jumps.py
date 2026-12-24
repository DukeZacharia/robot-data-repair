import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("original/vials")
LIMIT = 20  # biggest normal move between two frames

info = json.loads((ROOT / "meta/info.json").read_text())
names = info["features"]["action"].get("names")
if isinstance(names, dict):
    names = next(iter(names.values()))
cols = ["episode_index", "frame_index", "action", "observation.state"]
files = sorted((ROOT / "data").rglob("*.parquet"))
df = pd.concat([pd.read_parquet(f, columns=cols) for f in files])

rows = []
for ep, g in df.groupby("episode_index"):
    g = g.sort_values("frame_index")
    act = np.stack(g["action"].to_numpy())
    state = np.stack(g["observation.state"].to_numpy())
    frames = g["frame_index"].to_numpy()
    labels = names or [f"joint_{j}" for j in range(act.shape[1])]
    step = np.diff(act, axis=0)
    still = np.all(step == 0, axis=1)
    for i, j in zip(*np.where(np.abs(step) > LIMIT)):
        if "gripper" in labels[j]:
            continue
        frozen, k = 0, i - 1
        while k >= 0 and still[k]:
            frozen, k = frozen + 1, k - 1
        end = min(i + 6, len(state) - 1)
        rows.append({
            "episode": ep, "frame": frames[i + 1], "seconds": round(frames[i + 1] / info["fps"], 2),
            "joint": labels[j], "command_jump": round(float(step[i, j]), 1),
            "arm_moved": round(float(state[end, j] - state[i, j]), 1),
            "frozen_before": frozen,
        })

out = pd.DataFrame(rows)
print(f"{df['episode_index'].nunique()} episodes, {len(df)} frames, {len(out)} jumps over {LIMIT}")
if len(out):
    out.to_csv("report/jumps-before.csv", index=False)
    print(f"Episodes affected: {sorted(int(e) for e in out['episode'].unique())}")
    print(out.to_string(index=False))
