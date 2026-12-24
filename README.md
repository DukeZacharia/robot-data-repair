# Finding command jumps in a public robot dataset

I checked a public robot-arm dataset for sudden jumps in its commands, looked at each jump frame by frame, and made a filtered copy without the affected recordings.

![Before: 75 recordings, 10 with a jump. After: 65 recordings, none with a jump over 20.](report/before-after.png)

| | Before | After |
|---|---:|---:|
| Episodes | 75 | 65 |
| Frames | 18,250 | 15,848 |
| Command jumps over 20 (gripper excluded) | 15, in 10 episodes | 0 |

The 10 episodes were **removed, not repaired**. That cost 2,402 frames, or 13.2% of the data.

## The dataset

[`sreetz-nv/so101_teleop_vials_rack_left`](https://huggingface.co/datasets/sreetz-nv/so101_teleop_vials_rack_left) holds 75 teleoperated recordings of an SO-101 arm, at 30 frames per second in LeRobot v3.0 format. NVIDIA's SO-101 course lists it as [75 sim-only demonstrations](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/datasets-and-models.html), so the arm movements described here happened in simulation.

## What I found

**The file structure was clean.** [trajlens](https://pypi.org/project/trajlens/), a dataset validator, gave the original 100/100. By default it skips four slower checks on datasets hosted online, including video decoding. None of the checks it listed looks for jumps in motion, so this result and the jumps below don't contradict each other.

**Ten episodes contained a command jump.** I compared each joint command with the one before it and flagged any change over 20 units. This found 15 joint jumps at 10 moments, one moment per episode. All 10 involved the wrist, and 5 also involved the shoulder.

**The arm rushed to catch up.** In episode 31, the wrist command changed by 0.7, then 25.5, then 2.4. The arm's own step rose from 0.2 to 8.8, then faded over the next frames. Across the dataset, 99.9% of wrist steps are under 8.3.

![Episode 31: the wrist command changes by 25.5 in one frame, while the simulated arm peaks at 8.8 and then slows down.](report/jump-episode-31.png)

<details>
<summary>All 15 jumps</summary>

| Episode | Frame | Time (s) | Joint | Command jump |
|---:|---:|---:|---|---:|
| 4 | 200 | 6.67 | wrist_flex | 26.5 |
| 21 | 119 | 3.97 | wrist_flex | -29.5 |
| 23 | 125 | 4.17 | wrist_flex | -20.1 |
| 25 | 218 | 7.27 | shoulder_lift | -27.9 |
| 25 | 218 | 7.27 | wrist_flex | 21.8 |
| 31 | 222 | 7.40 | wrist_flex | 25.5 |
| 47 | 225 | 7.50 | wrist_flex | 33.0 |
| 57 | 196 | 6.53 | shoulder_lift | -26.2 |
| 57 | 196 | 6.53 | wrist_flex | 33.4 |
| 59 | 174 | 5.80 | shoulder_lift | -21.5 |
| 59 | 174 | 5.80 | wrist_flex | 23.9 |
| 64 | 148 | 4.93 | shoulder_lift | 24.5 |
| 64 | 148 | 4.93 | wrist_flex | -20.1 |
| 67 | 258 | 8.60 | shoulder_lift | -20.5 |
| 67 | 258 | 8.60 | wrist_flex | 33.4 |

</details>

## What might have caused it

I don't know the cause for certain. The commands never froze before a jump, and each jump was a single large step between small ones. A brief pause in the control loop while the operator kept moving would fit that pattern, but a very fast hand movement isn't ruled out.

## Why I removed the episodes

Smoothing the commands would have hidden the jump without changing what the arm did, so the commands would no longer match the recorded motion. Removing whole episodes is simple and easy to check, but it also discards good frames. Cutting out only the affected section would keep more data.

## Earlier work

I didn't discover these jumps. A [public audit by jbpark0826](https://discuss.huggingface.co/t/report-cards-01-three-public-lerobot-datasets-audited/191907) had already reported 15 abrupt command jumps in this dataset, and it led me here. In the follow-up discussion, the author found that the arm ramps after the command instead of jumping with it, which points away from dropped frames. They left open whether the cause was a fast hand or a teleoperation artefact.

The two results are not the same, even though both total 15. The audit flagged 15 episodes, using its own threshold and including the gripper. My scan found 15 joint jumps in 10 episodes and leaves the gripper out. So **at least 5 episodes that the audit flagged are still in the filtered copy**, and I haven't compared the two lists episode by episode.

## Limits

- The limit of 20 is a value I chose, not a standard. A different limit would flag different episodes.
- All 65 remaining episodes still point to their original video files. I haven't tested the filtered copy in training.
- Still frames around all 10 jumps, from both cameras, show the arm speeding up with no visible cut. They don't show what caused the jumps.
- I didn't train a model, so I can't say whether removing these episodes improves results.

## Reproduce it

You need Python 3.12 or newer.

```bash
pip install huggingface_hub pandas pyarrow trajlens 'lerobot[dataset]'
mkdir -p original fixed report

# Download the data and check its structure
hf download sreetz-nv/so101_teleop_vials_rack_left --repo-type dataset --local-dir original/vials
trajlens lint sreetz-nv/so101_teleop_vials_rack_left

# Find the jumps, then print the frames around each one
python scripts/find_jumps.py
python scripts/check_jumps.py

# Make a copy without the affected episodes
lerobot-edit-dataset \
  --repo_id sreetz-nv/so101_teleop_vials_rack_left \
  --root original/vials \
  --new_repo_id local/vials_fixed \
  --new_root fixed/vials \
  --operation.type delete_episodes \
  --operation.episode_indices "[4,21,23,25,31,47,57,59,64,67]"

# Scan the copy
python scripts/check_fixed.py
```

This repository contains only scripts and findings. The dataset page showed no licence on 24 December 2026, so the filtered copy isn't included.
