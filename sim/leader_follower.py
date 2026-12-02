"""Two SO-101 arms side by side: you move the leader, the follower copies it.

Run:
    conda activate lerobot
    cd ~/Documents/so101-robot/sim
    mjpython leader_follower.py

How to move the leader:
    In the MuJoCo window, open the "Control" panel on the right side.
    Drag the sliders named leader_... and watch the follower copy you.
    (Ignore the follower_... sliders - the script overwrites them every step.)
"""
import time
from collections import deque
from pathlib import Path

import mujoco
import mujoco.viewer

MODEL_DIR = Path(__file__).parent / "SO-ARM100/Simulation/SO101"
ARM = MODEL_DIR / "so101_new_calib.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

# Mirror mode: the follower moves like a reflection of the leader.
# Spinning (pan) and twisting (roll) flip direction; bending stays the same.
MIRROR = True
MIRROR_SIGNS = {"shoulder_pan": -1, "wrist_roll": -1}

# Lag: the follower copies what the leader did this many seconds ago. 0 = no lag.
LAG_SECONDS = 2.0

# Freeze: the follower ignores these joints and holds them at 0 degrees.
# Example: ["elbow_flex", "wrist_flex"]. Empty list = copy every joint.
FREEZE = ["elbow_flex"]

BLUE = [0.35, 0.55, 0.95, 1.0]
WHITE = [0.95, 0.95, 0.95, 1.0]


def build_scene():
    """A floor, a light, and two copies of the arm: leader_ on the left, follower_ on the right."""
    spec = mujoco.MjSpec()
    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05], rgba=[0.2, 0.3, 0.4, 1])

    for prefix, y in [("leader_", 0.2), ("follower_", -0.2)]:
        arm = mujoco.MjSpec.from_file(str(ARM))
        arm.meshdir = str(MODEL_DIR / "assets")  # so each copy can find its 3D shapes
        frame = spec.worldbody.add_frame(pos=[0, y, 0])
        spec.attach(arm, prefix=prefix, frame=frame)
    return spec.compile()


model = build_scene()
data = mujoco.MjData(model)

# Leader is blue, follower is white. Servos stay black on both.
for i in range(model.nmat):
    name = model.material(i).name
    if "sts3215" not in name:
        model.mat_rgba[i] = BLUE if name.startswith("leader_") else WHITE

leader_joints = [model.joint("leader_" + j).qposadr[0] for j in JOINTS]
follower_motors = [model.actuator("follower_" + j).id for j in JOINTS]
signs = [MIRROR_SIGNS.get(j, 1) if MIRROR else 1 for j in JOINTS]
frozen = [j in FREEZE for j in JOINTS]

# A queue of past leader poses. New ones go in the back; the follower reads
# the oldest one from the front, which is LAG_SECONDS old once the queue fills up.
lag_steps = int(LAG_SECONDS / model.opt.timestep)
history = deque(maxlen=lag_steps + 1)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # 1. Read where every leader joint is right now, and save it.
        history.append([data.qpos[adr] for adr in leader_joints])
        # 2. Grab the oldest saved pose (the lagged one).
        delayed = history[0]
        # 3. Send it to the follower, skipping frozen joints and flipping mirrored ones.
        for angle, motor, sign, is_frozen in zip(delayed, follower_motors, signs, frozen):
            data.ctrl[motor] = 0.0 if is_frozen else sign * angle

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
