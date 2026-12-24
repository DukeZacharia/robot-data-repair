import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("original/vials")
info = json.loads((ROOT / "meta/info.json").read_text())
names = info["features"]["action"]["names"]
if isinstance(names, dict):
    names = next(iter(names.values()))
cols = ["episode_index", "frame_index", "action", "observation.state"]
df = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted((ROOT / "data").rglob("*.parquet"))])
steps = {}
for ep, g in df.groupby("episode_index"):
    g = g.sort_values("frame_index")
    steps[ep] = [np.diff(np.stack(g[c].to_numpy()), axis=0) for c in ("action", "observation.state")]
all_arm = np.abs(np.concatenate([s[1] for s in steps.values()]))

def show(values):
    return " ".join(f"{v:6.1f}" for v in values)

for r in pd.read_csv("report/jumps-before.csv").itertuples():
    j, i = names.index(r.joint), r.frame - 1
    cmd, arm = (s[:, j] for s in steps[r.episode])
    print(f"\nepisode {r.episode} frame {r.frame} {r.joint}  (arm step, 99.9% are under {np.percentile(all_arm[:, j], 99.9):.1f})")
    print("  command:", show(cmd[max(i - 3, 0):i + 7]))
    print("  arm:    ", show(arm[max(i - 3, 0):i + 7]))
