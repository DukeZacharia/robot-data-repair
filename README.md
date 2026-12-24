# Command jumps in a robot arm dataset

I went through a public SO-101 dataset looking for sudden jumps in the arm commands. 19 of the 75 episodes have one. I cut those moments out and kept the rest, which costs 1.1% of the frames.

| | Original | First try: remove episodes | Final: cut the jumps |
|---|---:|---:|---:|
| Episodes | 75 | 65 | 83 |
| Frames | 18,250 | 15,848 | 18,052 |
| Frames lost | | 13.2% | 1.1% |
| Arm jumps left (over 12, joints combined) | 19 | 9 | 0 |

There are more episodes in the final version because 8 recordings are split in two, one part before the jump and one after.

## Dataset

[`sreetz-nv/so101_teleop_vials_rack_left`](https://huggingface.co/datasets/sreetz-nv/so101_teleop_vials_rack_left): 75 teleoperated episodes, 30 fps, LeRobot v3.0. It's all simulation, NVIDIA lists it as [sim-only](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/datasets-and-models.html) in their SO-101 course.

## What a jump looks like

In episode 31 the wrist command changes by 0.7, then 25.5, then 2.4. The arm can't follow that in one frame: its own step goes from 0.2 to 8.8 and then dies down. For scale, 99.9% of wrist steps in the dataset are under 8.3.

![Episode 31: the wrist command changes by 25.5 in one frame, while the simulated arm peaks at 8.8 and then slows down.](report/jump-episode-31.png)

A file check doesn't show this. [trajlens](https://pypi.org/project/trajlens/) gave the online dataset 100/100, and nothing in its list looks for jumps in the motion.

## First try

I checked each joint on its own, flagged anything over 20 and skipped the gripper. That gave 15 joint jumps in 10 episodes, and I removed those episodes.

![First try. Before: 75 recordings, 10 with a jump. After: 65 recordings, none with a single joint jump over 20.](report/before-after.png)

Two problems. It threw away a lot of good frames, and it missed jumps that are spread over several joints.

## Final version

Now I combine the five arm joints into one number per frame. That separates the jumps much better: 19 frames are at 14.3 or more, and the next biggest is 11.6. I put the limit at 12, in the gap.

For each jump I drop the frames from the jump until the arm has caught up with the command. The parts before and after become separate episodes, and leftovers shorter than one second are dropped. The videos aren't re-encoded.

<details>
<summary>All 19 arm jumps</summary>

| Episode | Frame | Combined jump | Biggest joint |
|---:|---:|---:|---|
| 1 | 96 | 21.5 | wrist_flex |
| 4 | 200 | 32.0 | wrist_flex |
| 21 | 119 | 33.7 | wrist_flex |
| 23 | 125 | 25.3 | wrist_flex |
| 25 | 218 | 37.0 | shoulder_lift |
| 26 | 131 | 14.8 | shoulder_lift |
| 31 | 222 | 28.4 | wrist_flex |
| 37 | 261 | 20.4 | wrist_flex |
| 42 | 277 | 21.9 | wrist_flex |
| 45 | 50 | 16.7 | shoulder_lift |
| 47 | 225 | 38.2 | wrist_flex |
| 51 | 137 | 14.3 | shoulder_lift |
| 57 | 196 | 42.5 | wrist_flex |
| 58 | 239 | 20.6 | wrist_flex |
| 59 | 174 | 32.3 | wrist_flex |
| 61 | 253 | 23.8 | wrist_flex |
| 63 | 196 | 19.9 | shoulder_lift |
| 64 | 148 | 32.2 | shoulder_lift |
| 67 | 258 | 39.7 | wrist_flex |

</details>

What I checked on the result:

- Commands and arm positions are identical to the original for every frame I kept.
- Images from both cameras, in every episode, match the original at the same moment (996 compared).
- LeRobot loads it and makes training batches.
- With `--deep`, trajlens gives it 65/100 because it says the saved averages are wrong. It says the same about the original dataset. I recalculated the averages for commands and arm positions and the saved ones are right.

## The gripper

Two episodes have a gripper jump, 30 (frame 84) and 34 (frame 241). I left them in, because it could simply be a fast open or close.

## Why does it happen?

I don't know. The commands never freeze right before any of the 19 jumps, it's just one big step between small ones. Maybe the control loop paused for a moment while the operator kept moving, maybe the operator was just fast.

## I wasn't the first

jbpark0826 had already [audited this dataset](https://discuss.huggingface.co/t/report-cards-01-three-public-lerobot-datasets-audited/191907) and flagged 15 episodes, which is how I got here. My first try only found 10 of them. The new scan finds all 15 in the [published results](https://github.com/parkjb0826/roboaudit/tree/HEAD/demo/demo_data/sreetz_so101_teleop_vials) (13 arm, 2 gripper), plus 6 smaller arm jumps: 26, 37, 45, 51, 58 and 63.

## Keep in mind

- I haven't trained anything on this, so I can't say if it helps.
- The limit of 12 fits this dataset. Anything from 12 to 14 finds the same 19 jumps. Another dataset needs its own.
- Four smaller sudden steps are still in there (episodes 29, 52, 71 and 73, between 7 and 10.5). They are close to the arm's normal fast movements, so I left them.
- The second half of a split recording starts in the middle of the task.
- The cut frames are still inside the video files, the episodes just skip them.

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

# First try: make a copy without the 10 episodes
lerobot-edit-dataset \
  --repo_id sreetz-nv/so101_teleop_vials_rack_left \
  --root original/vials \
  --new_repo_id local/vials_fixed \
  --new_root fixed/vials \
  --operation.type delete_episodes \
  --operation.episode_indices "[4,21,23,25,31,47,57,59,64,67]"

python scripts/check_fixed.py

# Final version: better scan, cut the jumps, check the result
python scripts/scan_combined.py original/vials report/combined-before.csv
python scripts/cut_jumps.py original/vials fixed/vials_cut
python scripts/check_cut.py original/vials fixed/vials_cut
```

The dataset page had no licence when I checked, so the data isn't in this repo, only the scripts and results.
