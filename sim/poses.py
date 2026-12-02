"""Move the SO-101 through a little routine: home -> reach -> wave -> home.

Run:
    conda activate lerobot
    cd ~/Documents/so101-robot/sim
    mjpython poses.py
"""
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer

SCENE = Path(__file__).parent / "SO-ARM100/Simulation/SO101/scene.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

# A pose is one angle (DEGREES) per joint, in the order above.
# Safe range is roughly -90 to 90. Edit these to change the routine.
POSES = {
    "home":       [0,   0,   0,   0, 0,  0],
    "reach":      [0,  45, -35,  15, 0, 60],
    "wave_up":    [0, -25, -70,   0, 0,  0],
    "wave_left":  [0, -25, -70,  35, 0,  0],
    "wave_right": [0, -25, -70, -35, 0,  0],
}

# True = glide between poses. False = send the final angles at once and let
# the servos rush there by themselves.
SMOOTH = False

# The routine: (pose name, seconds to get there).
ROUTINE = [
    ("home", 1.0),
    ("reach", 2.0),
    ("home", 1.5),
    ("wave_up", 1.5),
    ("wave_left", 0.4),
    ("wave_right", 0.4),
    ("wave_left", 0.4),
    ("wave_right", 0.4),
    ("wave_up", 0.4),
    ("home", 1.5),
]

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)
actuator_ids = [model.actuator(name).id for name in JOINTS]

# Paint the printed parts white; leave the black servos alone.
for i in range(model.nmat):
    if "sts3215" not in model.material(i).name:
        model.mat_rgba[i] = [0.95, 0.95, 0.95, 1.0]


def set_pose(degrees):
    for idx, angle in zip(actuator_ids, degrees):
        data.ctrl[idx] = math.radians(angle)  # servos want radians, so convert here


def move_to(viewer, start, goal, seconds):
    """Slide smoothly from one pose to another over `seconds`."""
    steps = max(1, int(seconds / model.opt.timestep))
    for step in range(steps + 1):
        if not viewer.is_running():
            return
        if SMOOTH:
            frac = step / steps
            frac = frac * frac * (3 - 2 * frac)  # ease in and out instead of a constant speed
        else:
            frac = 1.0  # jump straight to the goal
        set_pose([a + (b - a) * frac for a, b in zip(start, goal)])
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)


with mujoco.viewer.launch_passive(model, data) as viewer:
    current = POSES["home"]
    while viewer.is_running():
        for name, seconds in ROUTINE:
            print(f"-> {name}")
            move_to(viewer, current, POSES[name], seconds)
            current = POSES[name]
