# so101-robot

Learning robotics with an SO-101 arm and LeRobot.

## What's in here

| folder | what it is |
|---|---|
| `robot-brain/` | Write a robot brain, get graded in a MuJoCo sim. `brains.py` is mine, `judge.py` grades it, `notes.html` is my notes. |
| `servo-motor-test/` | Small projects on the real arm: read/move servos, teleop, face tracker, record + replay. |
| `sim/` | First MuJoCo scripts (wiggle, poses, leader/follower). The robot model lives in `sim/SO-ARM100/`. |
| `html-explanations/` | Explainer pages for the `sim/` scripts. |
| `colab/` | Stuff for training on Google Colab. |
| `quirks-log.md` | Every interesting quirk or problem hit along the way (startup idea material). |

## Not in git (too big, or not mine)

- `outputs/`: training checkpoints and camera captures
- `colab/*.zip`: the dataset zip
- `sim/SO-ARM100/`: the robot model. Get it with:

```bash
git clone https://github.com/TheRobotStudio/SO-ARM100.git sim/SO-ARM100
```

## Setup

```bash
conda activate lerobot
```

Grade a brain:

```bash
cd robot-brain
python judge.py 3
```
