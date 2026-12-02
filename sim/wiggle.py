"""Open the SO-101 in a MuJoCo window and wiggle each joint.

Run (Mac needs `mjpython` instead of `python` for the 3D window):
    conda activate lerobot
    cd ~/Documents/so101-robot/sim
    mjpython wiggle.py
"""
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer

SCENE = Path(__file__).parent / "SO-ARM100/Simulation/SO101/scene.xml"

# Same names as the real arm's motors, in order from the base up.
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# Paint the printed parts white; leave the black servos alone.
for i in range(model.nmat):
    if "sts3215" not in model.material(i).name:
        model.mat_rgba[i] = [0.95, 0.95, 0.95, 1.0]


def set_joint(name, degrees):
    """Tell one motor which angle (in degrees) to move to."""
    data.ctrl[model.actuator(name).id] = math.radians(degrees)  # servos want radians


with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()
    while viewer.is_running():
        t = time.time() - start
        # Move one joint at a time for 3 seconds each, then loop.
        active = JOINTS[int(t // 3) % len(JOINTS)]
        for name in JOINTS:
            set_joint(name, 35 * math.sin(2 * t))  # swing between -35 and +35 degrees

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
