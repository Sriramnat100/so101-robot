"""van_data.py: loads your 50 van demos. YOU DON'T NEED TO READ THIS FILE.
(brains.py explains everything your brain gets. This file just builds it.)

    from van_data import load_demos
    train, test = load_demos()

train = 45 demos your brain is allowed to learn from.
test  = 5 demos the judge keeps hidden (one per van spot) to grade your brain.

Each demo is a dict:
    demo["state"]   numpy array (T, 6)  where the follower arm WAS at each frame
    demo["action"]  numpy array (T, 6)  where the leader arm TOLD it to go at that frame
    demo["van"]     numpy array (2,)    where the van was on the table (x, y in cm, robot base = 0, 0)
    demo["box"]     numpy array (2,)    where the van got dropped into the box (x, y in cm)
    demo["grab_pose"] numpy array (6,)  your 6 joint angles at the moment you closed the gripper on the van
    demo["drop_pose"] numpy array (6,)  your 6 joint angles at the moment you opened it over the box
    demo["start_moving"] a frame number: the first frame where you moved the arm (before it, you sat still)
    demo["episode"] which episode of the dataset it is (0-49)

T = number of frames (30 per second, so ~480 frames = 16 s).
The 6 columns are always in this order (JOINTS below). Joints are in degrees,
0 = middle of the range. The gripper is 0 (closed) to 100 (open).

The van/box spots come from running your real joint angles through the sim arm
(forward kinematics) at the moment you closed / opened the gripper.
"""

import glob
import math
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = Path.home() / ".cache/huggingface/lerobot/sriramnat/so101_van"
SCENE = Path(__file__).resolve().parent.parent / "sim/SO-ARM100/Simulation/SO101/scene.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FPS = 30

# One hidden test demo per van spot (the 5 batches of 10 were recorded at 5 spots).
TEST_EPISODES = [4, 14, 24, 34, 44]

# Gripper thresholds used to find "you grabbed" / "you let go" moments.
GRIP_OPEN = 30
GRIP_CLOSED = 25


def to_sim(values):
    """Real units (degrees, gripper 0-100) -> sim joint radians."""
    r = np.radians(np.asarray(values, dtype=float))
    r[5] = math.radians(-10 + float(values[5]) * 1.1)
    return r


def from_sim(radians):
    """Sim joint radians -> real units (degrees, gripper 0-100)."""
    v = np.degrees(np.asarray(radians, dtype=float))
    v[5] = (v[5] + 10) / 1.1
    return v


def find_grab_and_release(gripper_commands):
    """First frame the gripper closes after opening (grab), then the next frame it opens (release).
    Returns (grab, release); either can be None."""
    g = np.asarray(gripper_commands)
    opened = np.flatnonzero(g > GRIP_OPEN)
    if len(opened) == 0:
        return None, None
    closes = np.flatnonzero(g[opened[0]:] < GRIP_CLOSED)
    if len(closes) == 0:
        return None, None
    grab = opened[0] + closes[0]
    reopens = np.flatnonzero(g[grab:] > GRIP_OPEN)
    release = grab + reopens[0] if len(reopens) else None
    return grab, release


class Arm:
    """The sim SO-101, used for forward kinematics: joint angles -> gripper tip position."""

    def __init__(self):
        import mujoco

        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.jnt_qposadr[self.model.joint(j).id] for j in JOINTS]
        self.site = self.model.site("gripperframe").id

    def tip_cm(self, state):
        self.data.qpos[self.qadr] = to_sim(state)
        self.mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site] * 100


def _load_rows():
    files = sorted(glob.glob(str(DATASET / "data/chunk-*/*.parquet")))
    if not files:
        raise FileNotFoundError(f"No dataset found at {DATASET}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_demos():
    """Returns (train, test): lists of demo dicts (see the top of this file)."""
    rows = _load_rows()
    arm = Arm()
    train, test = [], []
    for episode, g in rows.groupby("episode_index"):
        g = g.sort_values("frame_index")
        state = np.stack(g["observation.state"].values).astype(np.float32)
        action = np.stack(g["action"].values).astype(np.float32)
        grab, release = find_grab_and_release(action[:, 5])
        # first frame where any joint you commanded is more than 3 degrees from where it started
        moved = np.abs(action - action[0]).max(axis=1) > 3
        start_moving = int(np.argmax(moved)) if moved.any() else 0
        van3 = arm.tip_cm(state[grab])
        box3 = arm.tip_cm(state[release])
        demo = {
            "episode": int(episode),
            "state": state,
            "action": action,
            "van": van3[:2].copy(),
            "box": box3[:2].copy(),
            "grab_pose": state[grab].copy(),
            "drop_pose": state[release].copy(),
            "start_moving": start_moving,
            # extra info the judge uses
            "_van3": van3,
            "_box3": box3,
            "_grab": int(grab),
            "_release": int(release),
            "_hold_grip": float(np.median(state[grab + 10:release, 5])),
        }
        (test if episode in TEST_EPISODES else train).append(demo)
    return train, test


if __name__ == "__main__":
    train, test = load_demos()
    print(f"{len(train)} train demos, {len(test)} test demos")
    d = train[0]
    print(f"demo {d['episode']}: {len(d['state'])} frames, van at {d['van'].round(1)} cm, box at {d['box'].round(1)} cm")
    print("first state :", d["state"][0].round(1))
    print("first action:", d["action"][0].round(1))
