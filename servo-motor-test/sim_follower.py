"""SimFollower: a 3D follower arm in a window, with the same functions as the real one.

Use it to test a script before you run it on the real arm. In your script, add:

    from sim_follower import SimFollower

then swap ONE line:

    follower = SO101Follower(follower_config)   # real arm
    follower = SimFollower()                    # 3D arm in a window

connect / get_observation / send_action / disconnect all work the same way.
Run your script with plain `python` like always. Ctrl+C works normally.

Units match the real arm: joints are in degrees (0 = middle of the range, the L pose),
and the gripper goes from 0 (closed) to 100 (open).

It's close to the real arm, but not exact: the sim arm moves a bit faster and smoother,
never overloads, and doesn't have your real arm's calibration quirks.
"""

import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

SCENE = Path(__file__).resolve().parent.parent / "sim/SO-ARM100/Simulation/SO101/scene.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def _to_sim(joint, value):
    """Real units -> sim radians. The sim gripper opens from -10 to 100 degrees."""
    if joint == "gripper":
        value = -10 + value * 1.1
    return math.radians(value)


def _from_sim(joint, radians):
    """Sim radians -> real units (degrees, or 0-100 for the gripper)."""
    value = math.degrees(radians)
    if joint == "gripper":
        value = (value + 10) / 1.1
    return value


class SimFollower:
    def __init__(self):
        self._window = None  # the separate program that shows the 3D arm
        self._latest = None  # newest joint positions reported by the window (sim radians)

    def connect(self):
        # The 3D window runs as its own little program (this same file, see the bottom).
        # That way Ctrl+C in your script still works like normal.
        self._window = subprocess.Popen(
            [sys.executable, __file__],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        threading.Thread(target=self._read_positions, daemon=True).start()

        deadline = time.time() + 30
        while self._latest is None:
            if self._window.poll() is not None or time.time() > deadline:
                raise ConnectionError("The sim window didn't start.")
            time.sleep(0.05)
        print("SimFollower connected (3D window).")

    def get_observation(self):
        self._check_connected()
        return {f"{j}.pos": _from_sim(j, rad) for j, rad in zip(JOINTS, self._latest)}

    def send_action(self, action):
        self._check_connected()
        targets = []
        for key, value in action.items():
            if not key.endswith(".pos"):
                continue  # the real arm ignores these too
            joint = key.removesuffix(".pos")
            if joint not in JOINTS:
                raise KeyError(f"Unknown joint {key!r}. Names look like 'shoulder_pan.pos'.")
            targets.append(f"{JOINTS.index(joint)}:{_to_sim(joint, float(value))}")
        try:
            self._window.stdin.write(" ".join(targets) + "\n")
            self._window.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            raise ConnectionError("The sim window was closed.") from None
        return action

    def disconnect(self):
        if self._window is not None:
            try:
                self._window.stdin.close()  # tells the window to close
            except (BrokenPipeError, OSError):
                pass
            try:
                self._window.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._window.kill()
            self._window = None
        print("SimFollower disconnected.")

    def _read_positions(self):
        for line in self._window.stdout:
            self._latest = [float(x) for x in line.split()]

    def _check_connected(self):
        if self._window is None:
            raise ConnectionError("SimFollower is not connected. Call connect() first.")
        if self._window.poll() is not None:
            raise ConnectionError("The sim window was closed.")


# ---------------------------------------------------------------------------
# Everything below runs inside the 3D window program, not in your script.
# ---------------------------------------------------------------------------

def _run_window():
    import mujoco
    import mujoco.viewer

    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is for your script; it closes this window
    targets = [0.0] * len(JOINTS)  # start by holding the L pose
    sim = {}

    def load():
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        # Starting camera: in front of the arm, slightly to the side.
        model.stat.center[:] = [0.10, 0.0, 0.18]
        model.stat.extent = 0.65
        model.vis.global_.azimuth = 205
        model.vis.global_.elevation = -12
        motors = [model.actuator(j).id for j in JOINTS]

        def control(m, d):
            for motor, target in zip(motors, targets):
                d.ctrl[motor] = target

        mujoco.set_mjcb_control(control)
        sim["data"] = data
        sim["qpos"] = [model.jnt_qposadr[model.joint(j).id] for j in JOINTS]
        return model, data

    def read_targets():
        for line in sys.stdin:
            for item in line.split():
                i, rad = item.split(":")
                targets[int(i)] = float(rad)
        os._exit(0)  # your script disconnected or ended -> close the window

    def report_positions():
        while True:
            if "data" in sim:
                d = sim["data"]
                print(" ".join(f"{d.qpos[a]:.5f}" for a in sim["qpos"]), flush=True)
            time.sleep(0.01)

    threading.Thread(target=read_targets, daemon=True).start()
    threading.Thread(target=report_positions, daemon=True).start()
    mujoco.viewer.launch(loader=load, show_left_ui=False, show_right_ui=False)


if __name__ == "__main__":
    _run_window()
