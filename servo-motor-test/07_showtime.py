"""
07_showtime.py: a ~55 second "personality" show for the SO-101 follower.

The arm falls asleep, wakes up, stretches, shakes it off, looks around,
notices the camera, leans in, talks to it, waves, dances, bows and goes
back to sleep.

1) Preview it in simulation first (no robot needed, makes showtime_preview.mp4):
       python 07_showtime.py --sim

2) Run it on the real arm:
       python 07_showtime.py

Robotics ideas used here:
  * Keyframes: the show is a list of moves ("be at this pose in N seconds").
  * Interpolation + easing: we compute the in-between poses, and an
    ease-in/ease-out curve makes every move start and stop gently.
  * Oscillators: breathing, waving and dancing are sine waves added on top
    of a pose. Offsetting their phases makes motion ripple down the arm.
  * Control loop: 50 times a second we ask "where should every joint be
    right now?" and send it with send_action(), just like teleop.
  * Sim first: the same timeline drives a MuJoCo model, so we can check
    speeds and table clearance before the real arm ever moves.
"""

import argparse
import math
import time
from pathlib import Path

PORT = "/dev/tty.usbmodem5B7B0168581"  # follower servo driver ("...81")
ROBOT_ID = "my_follower"
RATE_HZ = 50  # control loop rate

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
IDX = {"pan": 0, "lift": 1, "elbow": 2, "wrist": 3, "roll": 4, "grip": 5}

# ----------------------------------------------------------------------------
# Poses: [pan, lift, elbow, wrist, roll, grip]
#
# Angles are LeRobot degrees: 0 = the middle of each joint's range, which is
# the L pose you calibrated in. For lift, elbow and wrist:
#     NEGATIVE = up / back        POSITIVE = down / forward
# pan is measured from wherever you aim the arm at the start (aim it at the
# camera). grip is 0 (closed) .. 100 (open), not degrees.
# ----------------------------------------------------------------------------
L_POSE  = [0,   0,   0,   0, 0,   5]  # upper arm up, forearm forward
SLEEP   = [0,  -5,  15,  90, 0,   3]  # head hanging down in front, ~5 cm off the table
GROGGY  = [0,  -5,  20,  35, 0,   5]  # head half up
STRETCH = [0, -20, -75, -10, 0,  90]  # reach for the sky, mouth wide open (yawn)
ALERT   = [0,  -5,   5, -10, 0,  10]  # like L, head slightly up
LEAN_IN = [0,  35, -35,   0, 0,  22]  # lean toward the camera, head level
WAVE_UP = [0, -15, -60, -15, 0,  80]  # forearm up, hand open
GROOVE  = [0, -10,  15,  -5, 0,  30]  # dance home pose
TA_DA   = [0, -25, -65, -25, 0, 100]  # arm up high, hand wide open
BOW     = [0,  20, -25,  85, 0,   5]  # lean forward, head down


def tweak(pose, **changes):
    """Copy a pose with a few joints changed, e.g. tweak(ALERT, pan=50)."""
    p = list(pose)
    for name, value in changes.items():
        p[IDX[name]] = value
    return p


def ease(x):
    """Ease in/out: 0 -> 1, starting and ending with zero speed."""
    x = min(max(x, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * x)


class Show:
    """A timeline of moves. at(t) says where every joint should be at time t."""

    def __init__(self, start_pose):
        self.moves = []  # (start_time, duration, fn) where fn(seconds_into_move) -> pose
        self.acts = []   # (start_time, name), printed while the show plays
        self.duration = 0.0
        self.pose = list(start_pose)  # where the arm is at the end of the timeline so far

    def act(self, name):
        self.acts.append((self.duration, name))

    def glide(self, target, secs):
        """Move every joint from the current pose to `target`, eased, in `secs` seconds."""
        a, b = list(self.pose), list(target)
        self._add(secs, lambda s: [x + (y - x) * ease(s / secs) for x, y in zip(a, b)])
        self.pose = b

    def hold(self, secs):
        p = list(self.pose)
        self._add(secs, lambda s: p)

    def wiggle(self, secs, **waves):
        """Add sine waves on top of the current pose. Each wave is (amplitude, hz, phase),
        e.g. wiggle(2, pan=(20, 1.0, 0)) sways the base +-20 degrees once a second."""
        base = list(self.pose)

        def fn(s):
            fade = ease(min(1.0, s / 0.4, (secs - s) / 0.4))  # fade in/out so it starts and stops smoothly
            p = list(base)
            for name, (amp, hz, phase) in waves.items():
                p[IDX[name]] += fade * amp * math.sin(2 * math.pi * hz * s + phase)
            return p

        self._add(secs, fn)

    def _add(self, secs, fn):
        self.moves.append((self.duration, secs, fn))
        self.duration += secs

    def at(self, t):
        for start, secs, fn in self.moves:
            if t < start + secs:
                return fn(t - start)
        return list(self.pose)


def build_show():
    s = Show(SLEEP)

    s.act("Zzz...")
    s.wiggle(3.0, lift=(2, 0.35, 0))  # slow breathing

    s.act("Waking up")
    s.glide(GROGGY, 1.5)
    s.wiggle(2.4, pan=(12, 0.42, 0), roll=(8, 0.42, math.pi))  # groggy look around

    s.act("Big stretch + yawn")
    s.glide(STRETCH, 1.6)
    s.hold(0.6)

    s.act("Shake it off")
    s.wiggle(1.2, roll=(12, 3.0, 0), grip=(8, 3.0, 0))
    s.glide(ALERT, 1.0)

    s.act("Looking around")
    s.glide(tweak(ALERT, pan=50, wrist=0), 1.4)
    s.hold(0.3)
    s.glide(tweak(ALERT, pan=50, wrist=0, roll=25), 0.4)  # curious head tilt
    s.hold(0.4)
    s.glide(tweak(ALERT, pan=-50, wrist=0), 2.0)
    s.hold(0.3)
    s.glide(tweak(ALERT, pan=-50, wrist=0, roll=-25), 0.4)
    s.hold(0.4)

    s.act("Wait... a camera?!")
    s.glide(tweak(ALERT, pan=-15), 0.8)  # drifting back...
    s.hold(0.25)
    s.glide(tweak(ALERT, pan=0, wrist=-15, grip=40), 0.3)  # double take!
    s.hold(0.7)
    s.glide(LEAN_IN, 1.3)  # lean in for a closer look
    s.glide(tweak(LEAN_IN, roll=30), 0.45)
    s.hold(0.35)
    s.glide(tweak(LEAN_IN, roll=-30), 0.6)
    s.hold(0.35)
    s.glide(LEAN_IN, 0.4)

    s.act("Talking to the camera")
    s.wiggle(2.6, grip=(15, 1.8, 0), wrist=(5, 1.8, math.pi / 2))

    s.act("Hello!")
    s.glide(WAVE_UP, 1.2)
    s.wiggle(3.0, pan=(22, 1.2, 0), wrist=(10, 1.2, math.pi / 2))

    s.act("Dance: bounce")
    s.glide(GROOVE, 0.8)
    s.wiggle(4.0, lift=(6, 2.0, 0), elbow=(10, 2.0, math.pi), pan=(25, 0.5, 0),
             roll=(30, 0.5, math.pi), grip=(20, 1.0, 0))
    s.act("Dance: snake wave")
    # Same frequency, phases shifted down the arm, so the motion ripples shoulder -> elbow -> wrist.
    s.wiggle(4.0, lift=(10, 1.0, 0), elbow=(18, 1.0, -math.pi / 2),
             wrist=(30, 1.0, -math.pi), pan=(15, 0.5, 0))

    s.act("Ta-da!")
    s.glide(TA_DA, 0.8)
    s.glide(tweak(TA_DA, roll=90), 0.8)  # twirl the hand
    s.glide(tweak(TA_DA, roll=-90), 1.4)
    s.glide(TA_DA, 0.8)
    s.hold(0.8)

    s.act("Thank you, thank you")
    s.glide(L_POSE, 1.0)
    s.glide(BOW, 1.3)
    s.hold(0.8)
    s.glide(L_POSE, 1.1)

    s.act("Goodnight")
    s.glide(STRETCH, 1.4)  # one more yawn
    s.hold(0.5)
    s.glide(SLEEP, 2.5)
    s.wiggle(4.0, lift=(2, 0.35, 0))
    return s


# ----------------------------------------------------------------------------
# Real robot
# ----------------------------------------------------------------------------
def safe_limits(robot, margin_deg=8.0):
    """Joint limits in LeRobot degrees from your calibration file, minus a safety margin."""
    limits = {}
    for joint, cal in robot.calibration.items():
        if joint == "gripper":
            limits[joint] = (2.0, 98.0)  # 0-100 scale
            continue
        half = (cal.range_max - cal.range_min) / 2 * 360 / 4095  # degrees from the middle to each end
        limits[joint] = (-half + margin_deg, half - margin_deg)
    return limits


def to_action(pose, pan_home, limits):
    action = {}
    for i, joint in enumerate(JOINTS):
        value = pose[i] + (pan_home if joint == "shoulder_pan" else 0.0)
        lo, hi = limits[joint]
        action[f"{joint}.pos"] = min(max(value, lo), hi)  # never command past the safe range
    return action


def play(robot, show, pan_home, limits):
    """The control loop: 50 times a second, look up the pose for 'now' and send it."""
    period = 1.0 / RATE_HZ
    acts = list(show.acts)
    start = time.perf_counter()
    tick = 0
    while True:
        t = time.perf_counter() - start
        if t >= show.duration:
            break
        while acts and t >= acts[0][0]:
            print(f"  [{t:5.1f}s] {acts.pop(0)[1]}")
        robot.send_action(to_action(show.at(t), pan_home, limits))
        tick += 1
        time.sleep(max(0.0, start + tick * period - time.perf_counter()))
    robot.send_action(to_action(show.at(show.duration), pan_home, limits))


def run_real(show):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    config = SO101FollowerConfig(port=PORT, id=ROBOT_ID, disable_torque_on_disconnect=False)
    robot = SO101Follower(config)
    limits = safe_limits(robot)

    print(f"\nSHOWTIME! The show is {show.duration:.0f} seconds long.")
    print("Before you start:")
    print("  - Base clamped to the table, nothing within reach of the arm")
    print("  - Camera in FRONT of the arm, a bit to the side")
    print("  - Keep a hand near the 12V plug. Ctrl+C stops the show.")
    input("\nHold the arm in the L pose, aimed at your camera, then press Enter...")
    robot.connect()  # torque ON
    print("Torque is on. Let go of the arm now!")
    time.sleep(2.0)

    try:
        obs = robot.get_observation()
        pan_home = obs["shoulder_pan.pos"]  # "facing the camera" = wherever you aimed it
        now = [obs[f"{j}.pos"] for j in JOINTS]
        now[0] = 0.0  # pan is relative to pan_home

        intro = Show(now)
        intro.act("Getting sleepy...")
        intro.glide(SLEEP, 3.0)
        play(robot, intro, pan_home, limits)

        for n in range(5, 0, -1):
            print(f"Start recording! Show begins in {n}...")
            time.sleep(1.0)
        play(robot, show, pan_home, limits)
        print("\nShow's over!")
    except KeyboardInterrupt:
        print("\nStopped. The arm is holding its last position.")
    finally:
        input("Hold the arm under the forearm, then press Enter to release it...")
        try:
            robot.bus.disable_torque()
        except Exception as e:
            print(f"Couldn't release every joint ({e}). Unplug the 12V to release it.")
        robot.disconnect()


# ----------------------------------------------------------------------------
# Simulation preview + safety check
# ----------------------------------------------------------------------------
def run_sim(show, out_path):
    import av
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw

    scene = Path(__file__).resolve().parent.parent / "sim/SO-ARM100/Simulation/SO101/scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    qadr = [model.jnt_qposadr[model.joint(j).id] for j in JOINTS]

    # Every mesh that moves up and down (not the base or the shoulder bracket).
    fixed = {0, model.body("base").id, model.body("shoulder").id}
    meshes = [g for g in range(model.ngeom)
              if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_bodyid[g] not in fixed]

    def set_pose(pose):
        for adr, deg in zip(qadr, pose):
            data.qpos[adr] = math.radians(deg)  # sim joints use radians; grip 0-100 maps to ~0-100 deg
        mujoco.mj_forward(model, data)

    def lowest_point_cm():
        lowest = 1e9
        with np.errstate(all="ignore"):  # hides harmless macOS math-library warnings
            for g in meshes:
                mesh = model.geom_dataid[g]
                a, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                verts = model.mesh_vert[a:a + n].astype(float) @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
                lowest = min(lowest, verts[:, 2].min())
        return lowest * 100

    intro = Show(L_POSE)
    intro.act("Getting sleepy...")
    intro.glide(SLEEP, 3.0)
    intro.hold(1.0)
    segments = [intro, show]

    # 1) Speed check: how fast does each joint ever need to move?
    dt = 1.0 / RATE_HZ
    max_speed = [0.0] * len(JOINTS)
    for seg in segments:
        prev = seg.at(0.0)
        for k in range(1, int(seg.duration / dt) + 1):
            cur = seg.at(k * dt)
            for i in range(len(JOINTS)):
                max_speed[i] = max(max_speed[i], abs(cur[i] - prev[i]) / dt)
            prev = cur

    # 2) Render a preview video and track how close the arm gets to the table.
    fps, width, height = 30, 640, 480
    renderer = mujoco.Renderer(model, height, width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.10, 0.0, 0.18]
    cam.distance, cam.azimuth, cam.elevation = 0.95, 205, -12

    container = av.open(str(out_path), mode="w")
    stream = None
    for codec in ("libx264", "h264_videotoolbox", "mpeg4"):
        try:
            stream = container.add_stream(codec, rate=fps)
            break
        except Exception:
            continue
    stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"

    closest = (1e9, 0.0, "")
    clock = 0.0
    for seg in segments:
        acts = list(seg.acts)
        act = ""
        for k in range(int(seg.duration * fps) + 1):
            t = k / fps
            while acts and t >= acts[0][0]:
                act = acts.pop(0)[1]
            set_pose(seg.at(t))
            low = lowest_point_cm()
            if low < closest[0]:
                closest = (low, clock + t, act)
            renderer.update_scene(data, cam)
            img = Image.fromarray(renderer.render())
            ImageDraw.Draw(img).text((12, 12), f"{clock + t:5.1f}s  {act}", fill=(255, 255, 0))
            frame = av.VideoFrame.from_ndarray(np.asarray(img), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        clock += seg.duration
    for packet in stream.encode():
        container.mux(packet)
    container.close()

    print(f"Show length: {clock:.1f} s (plus a 5 s countdown on the real arm)")
    print("Fastest each joint has to move (the servos top out around 270 deg/s):")
    for joint, speed in zip(JOINTS, max_speed):
        unit = "units/s" if joint == "gripper" else "deg/s"
        print(f"  {joint:14s} {speed:6.0f} {unit}")
    print(f"Closest the arm gets to the table: {closest[0]:.1f} cm (at {closest[1]:.1f}s, '{closest[2]}')")
    print(f"Preview saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SO-101 follower showtime")
    parser.add_argument("--sim", action="store_true", help="preview in MuJoCo instead of moving the real arm")
    args = parser.parse_args()

    show = build_show()
    if args.sim:
        run_sim(show, Path(__file__).resolve().parent / "showtime_preview.mp4")
    else:
        run_real(show)
