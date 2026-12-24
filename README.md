# Command jumps in a robot arm dataset

I went through a public SO-101 dataset looking for sudden jumps in the arm commands. 10 of the 75 episodes had one, so I made a copy without them.

![Before: 75 recordings, 10 with a jump. After: 65 recordings, none with a jump over 20.](report/before-after.png)

| | Before | After |
|---|---:|---:|
| Episodes | 75 | 65 |
| Frames | 18,250 | 15,848 |
| Jumps over 20 (no gripper) | 15, in 10 episodes | 0 |

I removed those episodes, I didn't repair them. It cost 2,402 frames (13.2%).

## Dataset

[`sreetz-nv/so101_teleop_vials_rack_left`](https://huggingface.co/datasets/sreetz-nv/so101_teleop_vials_rack_left): 75 teleoperated episodes, 30 fps, LeRobot v3.0. It's all simulation, NVIDIA lists it as [sim-only](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/datasets-and-models.html) in their SO-101 course.

## What I found

I ran [trajlens](https://pypi.org/project/trajlens/) first and it gave the dataset 100/100. That covers the file structure. It skips a few slow checks on online datasets, and nothing in its list looks for jumps in the motion.

So I compared each joint command with the previous frame and flagged anything that changed by more than 20. That gave 15 joint jumps in 10 episodes. The wrist is involved every time, the shoulder in 5 of them.

Episode 31 is a good example. The wrist command changes by 0.7, then 25.5, then 2.4. The arm can't follow that in one frame: its own step goes from 0.2 to 8.8 and then dies down. For scale, 99.9% of wrist steps in the dataset are under 8.3.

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

## Why does it happen?

I don't know. The commands never freeze before a jump, it's just one big step between small ones. Maybe the control loop paused for a moment while the operator kept moving, maybe the operator was just fast.

## Why remove whole episodes?

If I smoothed the commands, they wouldn't match what the arm did anymore. Dropping the episodes is easy to check, but it throws away good frames too. Cutting only the bad part would keep more data.

## I wasn't the first

jbpark0826 had already [audited this dataset](https://discuss.huggingface.co/t/report-cards-01-three-public-lerobot-datasets-audited/191907) and reported 15 jumps, which is how I got here. That thread also looks at how the arm ramps up after the command, and leaves the cause open.

Both of us got 15, but it's not the same 15. The audit flagged 15 episodes, with its own threshold and the gripper included. Mine is 15 joint jumps in 10 episodes, without the gripper. So at least 5 of the episodes flagged there are still in my copy. I haven't compared the two lists.

## Keep in mind

- 20 is a number I picked. Another limit gives other episodes.
- The remaining 65 episodes still point to their original video files.
- Still frames around the 10 jumps show the arm speeding up, with no visible cut. They don't show why.
- I haven't trained anything on this, so I can't say if it helps.

## Run it yourself

Python 3.12 or newer.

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

The dataset page had no licence when I checked, so the data isn't in this repo, only the scripts and results.
