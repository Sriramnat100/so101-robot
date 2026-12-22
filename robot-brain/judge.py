"""judge.py: the grader. YOU DON'T NEED TO READ THIS FILE.

Think of it like a game engine: you just run it and read what it prints.

    python judge.py 0             grade Level0 from brains.py
    python judge.py 1             grade Level1
    python judge.py bonus         grade Bonus  (bonus2 for Bonus2)
    python judge.py 1 --spot 3    make the video for test spot 3 (default: spot 1)
    python judge.py 1 --no-video  skip the video (faster)
    python judge.py scores        just show the scoreboard

What it does, in plain words:
  1. Loads your 50 van demos and hides 5 of them (one per van spot) as the test.
  2. Hands your brain the other 45 to learn from.
  3. QUIZ: shows your brain the REAL arm, frame by frame, and checks how far its
     guesses are from what you actually did (in degrees).
  4. SOLO RUN: lets your brain drive a sim arm by itself. A fake van sits where your
     real van was. Closing the gripper within 3 cm of it grabs it; letting go within
     6 cm of where you dropped it counts as "in the box".
  5. Prints a score, updates the scoreboard, and pops open a graph + a video
     (your real demo on the left, your brain in the sim on the right).
Results go in judge_results/.
"""

import argparse
import datetime
import importlib.util
import inspect
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import van_data  # noqa: E402
from van_data import FPS, GRIP_CLOSED, GRIP_OPEN, JOINTS, from_sim, to_sim  # noqa: E402

BRAIN_FILE = HERE / "brains.py"
RESULTS = HERE / "judge_results"
SCOREBOARD = RESULTS / "scoreboard.json"

GRAB_RADIUS_CM = 3.0
DROP_RADIUS_CM = 6.0
EXTRA_FRAMES = 3 * FPS  # the solo run lasts 3 s longer than your demo, in case your brain is slow
SHORT = ["pan", "lift", "elbow", "w_flex", "w_roll", "grip"]


class BrainError(Exception):
    pass


# --------------------------------------------------------------------------------------
# Loading and calling the brain
# --------------------------------------------------------------------------------------
def class_name(level):
    if level.lower().startswith("bonus"):
        # bonus3.5 -> Bonus3_5 (a class name can't have a dot in it)
        return "Bonus" + level[5:].replace(".", "_")
    if level.startswith("Level"):
        return level
    return f"Level{int(level)}"


def load_brain_class(path, name):
    spec = importlib.util.spec_from_file_location("robot_brain", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["robot_brain"] = module
    spec.loader.exec_module(module)
    cls = getattr(module, name, None)
    if cls is None:
        sys.exit(f"\nThere's no class called {name} in {path.name} yet. Write it, then run this again.\n")
    return cls


class Driver:
    """Calls brain.act() and checks what comes back."""

    def __init__(self, brain):
        self.brain = brain
        params = inspect.signature(brain.act).parameters
        # act() can ask for any of these by naming them as parameters; the judge passes
        # the hidden demo's value: van, box (x, y in cm), grab_pose, drop_pose (6 angles).
        self.wants = [k for k in ("van", "box", "grab_pose", "drop_pose") if k in params]
        # If act() has a parameter called "recording", the judge always passes 0.
        self.wants_recording = "recording" in params
        self.seconds = []

    def reset(self):
        if hasattr(self.brain, "reset"):
            self.brain.reset()

    def act(self, state, t, demo):
        state = np.array(state, dtype=float)
        start = time.perf_counter()
        extra = {k: np.array(demo[k], dtype=float) for k in self.wants}
        if self.wants_recording:
            extra["recording"] = 0
        out = self.brain.act(state, t, **extra)
        self.seconds.append(time.perf_counter() - start)
        if hasattr(out, "detach"):  # a torch tensor
            out = out.detach().cpu().numpy()
        try:
            a = np.asarray(out, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            raise BrainError(f"act() has to return 6 numbers, but it returned {type(out).__name__}: {out!r}")
        if a.shape != (6,):
            raise BrainError(f"act() has to return 6 numbers (one per joint), but it returned {a.size}.")
        if not np.all(np.isfinite(a)):
            raise BrainError(f"act() returned {a.round(2)} at frame {t}: NaN or infinity.")
        return a


# --------------------------------------------------------------------------------------
# The sim arm
# --------------------------------------------------------------------------------------
class Sim:
    def __init__(self):
        import mujoco

        self.mj = mujoco
        m = self.model = mujoco.MjModel.from_xml_path(str(van_data.SCENE))
        self.data = mujoco.MjData(m)
        self.qadr = [m.jnt_qposadr[m.joint(j).id] for j in JOINTS]
        self.motors = [m.actuator(j).id for j in JOINTS]
        self.site = m.site("gripperframe").id
        self.floor = m.geom("floor").id
        # The table is just for looks: nothing collides with it, so the sim never fights your brain.
        m.geom_contype[self.floor] = 0
        m.geom_conaffinity[self.floor] = 0
        # The floor starts at the origin, so MuJoCo glues it to the world frame and ignores
        # geom_pos. Unglue it so we can slide the table up/down per van spot.
        m.geom_sameframe[self.floor] = 0
        self.lo = m.actuator_ctrlrange[self.motors, 0].copy()
        self.hi = m.actuator_ctrlrange[self.motors, 1].copy()
        self.substeps = round((1 / FPS) / m.opt.timestep)

    def reset(self, state, table_z_cm):
        self.mj.mj_resetData(self.model, self.data)
        self.model.geom_pos[self.floor][2] = table_z_cm / 100
        q = to_sim(state)
        self.data.qpos[self.qadr] = q
        self.data.ctrl[self.motors] = np.clip(q, self.lo, self.hi)
        self.mj.mj_forward(self.model, self.data)

    def state(self):
        return from_sim(self.data.qpos[self.qadr])

    def tip_cm(self):
        return self.data.site_xpos[self.site] * 100

    def step(self, command):
        self.data.ctrl[self.motors] = np.clip(to_sim(command), self.lo, self.hi)
        for _ in range(self.substeps):
            self.mj.mj_step(self.model, self.data)


# --------------------------------------------------------------------------------------
# The two tests
# --------------------------------------------------------------------------------------
def quiz(driver, demo):
    driver.reset()
    guesses = np.array([driver.act(s, t, demo) for t, s in enumerate(demo["state"])])
    return guesses, np.abs(guesses - demo["action"]).mean(axis=0)


def table_height(demo):
    return demo["_van3"][2] - 1.8  # so the drawn van sits on the table under your real grab point


def solo_run(driver, sim, demo):
    van_home = demo["_van3"].copy()
    box = demo["_box3"]
    sim.reset(demo["state"][0], table_height(demo))
    driver.reset()

    run = {"state": [], "command": [], "tip": [], "van": [], "qpos": [], "status": []}
    phase, armed, offset = "table", False, None
    attempts, grab, release, drop = [], None, None, None
    status = "reaching..."
    for t in range(len(demo["state"]) + EXTRA_FRAMES):
        s = sim.state()
        a = driver.act(s, t, demo)
        command = a.copy()
        if phase == "held":
            # The van is between the fingers, so the gripper can't close past it.
            command[5] = max(command[5], demo["_hold_grip"])
        sim.step(command)
        tip = sim.tip_cm().copy()

        if a[5] > GRIP_OPEN:
            armed = True
        if phase == "table" and armed and a[5] < GRIP_CLOSED:
            armed = False
            miss = float(np.linalg.norm(tip - van_home))
            attempts.append({"frame": t, "tip": tip, "miss": miss})
            if miss <= GRAB_RADIUS_CM:
                phase, grab, offset = "held", t, van_home - tip
                status = f"grabbed the van! (gripper {miss:.1f} cm from it)"
            else:
                status = f"closed the gripper {miss:.1f} cm from the van: missed"
        elif phase == "held" and a[5] > GRIP_OPEN:
            phase, release, drop = "dropped", t, tip
            gap = float(np.linalg.norm((tip - box)[:2]))
            status = "VAN IN THE BOX!" if gap <= DROP_RADIUS_CM else f"dropped the van {gap:.1f} cm from the box"

        if phase == "held":
            van_now = tip + offset
        elif phase == "dropped":
            van_now = np.array([drop[0], drop[1], van_home[2]])  # falls onto the table / box floor
        else:
            van_now = van_home
        run["state"].append(s)
        run["command"].append(a)
        run["tip"].append(tip)
        run["van"].append(van_now.copy())
        run["qpos"].append(sim.data.qpos.copy())
        run["status"].append(status)

    run = {k: (np.array(v) if k != "status" else v) for k, v in run.items()}
    n = len(demo["state"])
    run["joint_error"] = np.abs(run["state"][:n] - demo["state"]).mean(axis=0)
    run["attempts"], run["grab"], run["release"], run["drop"] = attempts, grab, release, drop

    if not attempts:
        run["outcome"], run["win"] = "never closed the gripper on anything", False
    elif phase == "table":
        best = min(x["miss"] for x in attempts)
        run["outcome"], run["win"] = f"missed the van (closest grab: {best:.1f} cm away)", False
    elif phase == "held":
        run["outcome"], run["win"] = "grabbed the van but never let go", False
    else:
        gap = float(np.linalg.norm((drop - box)[:2]))
        miss = [x["miss"] for x in attempts if x["frame"] == grab][0]
        if gap <= DROP_RADIUS_CM:
            run["outcome"], run["win"] = f"VAN IN THE BOX  (grab {miss:.1f} cm off, drop {gap:.1f} cm off)", True
        else:
            run["outcome"], run["win"] = f"grabbed it, but dropped it {gap:.1f} cm from the box", False
    run["through_table"] = bool((run["tip"][:, 2] < table_height(demo) - 1.0).any())
    return run


# --------------------------------------------------------------------------------------
# Scoreboard
# --------------------------------------------------------------------------------------
def load_scores():
    if SCOREBOARD.exists():
        return json.loads(SCOREBOARD.read_text())
    return {}


def print_scores(scores, highlight=None):
    if not scores:
        print("Scoreboard is empty. Run: python judge.py 0")
        return
    print("\nSCOREBOARD                       vans   quiz miss   solo-run joint miss")
    for name in sorted(scores, key=lambda k: (k.startswith("Bonus"), k)):
        s = scores[name]
        mark = " <- just now" if name == highlight else ""
        print(f"  {name:7s} {s['nickname'][:22]:22s}  {s['vans']}/5   {s['quiz']:5.1f} deg   {s['solo']:5.1f} deg{mark}")


# --------------------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------------------
def make_graph(path, name, nickname, test, runs, spot, scores):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    vans = sum(r["win"] for r in runs)
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(3, 4, width_ratios=[1.25, 1.25, 1, 1], hspace=0.45, wspace=0.3)
    fig.suptitle(f"{name}: {nickname}    {vans}/5 vans in the box", fontsize=16, fontweight="bold")

    # --- Map: top-down view of the table ---
    ax = fig.add_subplot(gs[0:2, 0:2])
    ax.set_title("Top-down view: where the van was vs. where your brain grabbed")

    def xy(p):  # sim (x forward, y left) -> plot (right, forward)
        return -p[1], p[0]

    ax.add_patch(Circle((0, 0), 5, color="0.6"))
    ax.text(0, 0, "robot", ha="center", va="center", fontsize=9)
    for i, (demo, run) in enumerate(zip(test, runs), start=1):
        vx, vy = xy(demo["_van3"])
        bx, by = xy(demo["_box3"])
        ax.add_patch(Circle((bx, by), DROP_RADIUS_CM, fill=False, ls=":", color="0.5"))
        ax.add_patch(Circle((vx, vy), GRAB_RADIUS_CM, fill=False, ls="--", color="tab:orange"))
        ax.plot(vx, vy, "s", color="tab:orange", ms=9)
        ax.annotate(f"spot {i}", (vx, vy), xytext=(8, -14), textcoords="offset points", fontsize=9)
        for att in run["attempts"]:
            gx, gy = xy(att["tip"])
            color = "tab:green" if att["frame"] == run["grab"] else "tab:red"
            ax.plot([vx, gx], [vy, gy], color=color, lw=0.8, alpha=0.6)
            ax.plot(gx, gy, "x", color=color, ms=10, mew=2.5)
        if run["drop"] is not None:
            dx, dy = xy(run["drop"])
            ax.plot(dx, dy, "v", color="tab:green" if run["win"] else "tab:red", ms=10)
    demo, run = test[spot - 1], runs[spot - 1]
    arm = van_data.Arm()
    real_path = np.array([arm.tip_cm(s) for s in demo["state"]])
    ax.plot(-real_path[:, 1], real_path[:, 0], "--", color="0.35", lw=1, label=f"your real gripper path (spot {spot})")
    ax.plot(-run["tip"][:, 1], run["tip"][:, 0], color="tab:blue", lw=1.5, label=f"brain's gripper path (spot {spot})")
    ax.plot([], [], "s", color="tab:orange", label="van (3 cm grab zone)")
    ax.plot([], [], "x", color="tab:green", mew=2.5, label="grab that worked")
    ax.plot([], [], "x", color="tab:red", mew=2.5, label="grab that missed")
    ax.plot([], [], "v", color="0.4", label="where it let go (box = dotted circle)")
    boxes = np.array([xy(d["_box3"]) for d in test]).mean(axis=0)
    ax.text(boxes[0], boxes[1] + DROP_RADIUS_CM + 1.5, "box", ha="center", fontsize=10, color="0.35")
    ax.set_xlim(-36, 40)
    ax.set_ylim(-8, 36)
    ax.set_aspect("equal")
    ax.set_xlabel("sideways (cm)")
    ax.set_ylabel("forward from the robot (cm)")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.25)

    # --- Scoreboard bars ---
    ax = fig.add_subplot(gs[2, 0:2])
    names = sorted(scores, key=lambda k: (k.startswith("Bonus"), k))
    ax.bar(names, [scores[n]["vans"] for n in names],
           color=["tab:blue" if n == name else "0.75" for n in names])
    ax.set_ylim(0, 5)
    ax.set_yticks(range(6))
    ax.set_title("Vans in the box, every brain so far")

    # --- Joints for one spot ---
    secs_real = np.arange(len(demo["state"])) / FPS
    secs_run = np.arange(len(run["state"])) / FPS
    for j in range(6):
        ax = fig.add_subplot(gs[j // 2, 2 + j % 2])
        ax.plot(secs_real, demo["state"][:, j], color="black", lw=1.2, label="you (real arm)")
        ax.plot(secs_run, run["state"][:, j], color="tab:blue", lw=1.2, label="brain (sim, solo)")
        ax.axvline(demo["_grab"] / FPS, color="0.6", ls=":", lw=1)
        ax.axvline(demo["_release"] / FPS, color="0.6", ls=":", lw=1)
        ax.set_title(f"{JOINTS[j]}  (off by {run['joint_error'][j]:.1f})", fontsize=10)
        ax.tick_params(labelsize=8)
        if j == 0:
            ax.legend(fontsize=7, loc="best")
        if j >= 4:
            ax.set_xlabel("seconds")
    fig.text(0.74, 0.015, f"Joints: test spot {spot} (episode {demo['episode']}). "
             "Dotted lines = when you grabbed / let go.", ha="center", fontsize=9)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Video: your real demo next to the brain in the sim
# --------------------------------------------------------------------------------------
def real_frames(demo, width, height):
    import av
    import pandas as pd

    eps = pd.concat([pd.read_parquet(f) for f in sorted(van_data.DATASET.glob("meta/episodes/chunk-*/*.parquet"))])
    row = eps[eps.episode_index == demo["episode"]].iloc[0]
    key = "videos/observation.images.front"
    file = (van_data.DATASET / "videos/observation.images.front"
            / f"chunk-{int(row[key + '/chunk_index']):03d}/file-{int(row[key + '/file_index']):03d}.mp4")
    start, end = float(row[key + "/from_timestamp"]), float(row[key + "/to_timestamp"])
    frames = []
    with av.open(str(file)) as container:
        stream = container.streams.video[0]
        container.seek(int(start / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            ts = float(frame.pts * stream.time_base)
            if ts < start - 1e-3:
                continue
            if ts >= end - 1e-3:
                break
            frames.append(frame.to_ndarray(format="rgb24", width=width, height=height))
    return frames


def make_video(path, name, sim, demo, run, spot):
    import av
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    w, h = 640, 360
    real = real_frames(demo, w, h)
    m, d = sim.model, sim.data
    m.geom_pos[sim.floor][2] = table_height(demo) / 100
    renderer = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera()
    # Roughly where your iPhone was: across the table, looking back at the robot.
    cam.lookat[:] = [0.13, -0.10, table_height(demo) / 100 + 0.05]
    cam.distance, cam.azimuth, cam.elevation = 0.72, 180, -36

    arm = van_data.Arm()
    real_path = np.array([arm.tip_cm(s) for s in demo["state"]]) / 100
    table = table_height(demo) / 100
    box = demo["_box3"] / 100
    box_top = box[2] - 0.03
    eye3 = np.eye(3).flatten()

    def add(scene, kind, size, pos, rgba):
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], kind, np.asarray(size, float),
                            np.asarray(pos, float), eye3, np.asarray(rgba, np.float32))
        scene.ngeom += 1

    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=15)
    container = av.open(str(path), mode="w")
    stream = None
    for codec in ("libx264", "h264_videotoolbox", "mpeg4"):
        try:
            stream = container.add_stream(codec, rate=FPS)
            break
        except Exception:
            continue
    stream.width, stream.height, stream.pix_fmt = 2 * w, h, "yuv420p"

    B, S = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_SPHERE
    for t in range(len(run["qpos"])):
        d.qpos[:] = run["qpos"][t]
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, cam)
        scene = renderer.scene
        # a stand under the robot (your real arm sits higher than the table in the sim's eyes)
        add(scene, B, [0.06, 0.05, -table / 2], [-0.005, 0, table / 2], [0.35, 0.35, 0.38, 1])
        # the open box you dropped the van into
        half, wall, mid = 0.06, 0.003, (box_top + table) / 2
        hz = (box_top - table) / 2
        white = [0.95, 0.95, 0.92, 1]
        add(scene, B, [half, half, wall], [box[0], box[1], table + wall], white)
        for dx, dy, sx, sy in ((half, 0, wall, half), (-half, 0, wall, half), (0, half, half, wall), (0, -half, half, wall)):
            add(scene, B, [sx, sy, hz], [box[0] + dx, box[1] + dy, mid], white)
        # where the van started, and the van itself
        add(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, [GRAB_RADIUS_CM / 100, 0.0005, 0],
            [demo["_van3"][0] / 100, demo["_van3"][1] / 100, table + 0.001], [1, 0.6, 0.1, 0.35])
        v = run["van"][t] / 100
        add(scene, B, [0.035, 0.018, 0.018], v, [1, 0.45, 0.05, 1])
        # your real gripper path (grey) and the brain's (blue)
        for p in real_path[::4]:
            add(scene, S, [0.003, 0, 0], p, [0.2, 0.2, 0.2, 0.5])
        for p in run["tip"][: t + 1 : 3] / 100:
            add(scene, S, [0.004, 0, 0], p, [0.1, 0.45, 1.0, 0.9])
        right = Image.fromarray(renderer.render())
        left = Image.fromarray(real[min(t, len(real) - 1)])
        canvas = Image.new("RGB", (2 * w, h))
        canvas.paste(left, (0, 0))
        canvas.paste(right, (w, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), f"YOU (real demo, episode {demo['episode']})", fill=(255, 255, 0), font=font,
                  stroke_width=2, stroke_fill=(0, 0, 0))
        if t >= len(real):
            draw.text((12, h - 30), "(your demo is over)", fill=(255, 255, 255), font=small,
                      stroke_width=2, stroke_fill=(0, 0, 0))
        draw.text((w + 12, 10), f"{name} brain, solo, in the sim  (spot {spot})", fill=(255, 255, 0), font=font,
                  stroke_width=2, stroke_fill=(0, 0, 0))
        draw.text((w + 12, h - 30), f"{t / FPS:4.1f}s  {run['status'][t]}", fill=(255, 255, 255), font=small,
                  stroke_width=2, stroke_fill=(0, 0, 0))
        frame = av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    renderer.close()


# --------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Grade a brain from brains.py")
    parser.add_argument("level", help="0, 1, 2, 3, 4, bonus2, bonus3, bonus3.5, bonus3.6, or 'scores'")
    parser.add_argument("--spot", type=int, default=1, choices=range(1, 6), help="which test spot gets the video")
    parser.add_argument("--no-video", action="store_true", help="skip the video")
    parser.add_argument("--no-open", action="store_true", help="don't pop open the graph and video")
    parser.add_argument("--brain-file", type=Path, default=BRAIN_FILE, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.level == "scores":
        print_scores(load_scores())
        return

    name = class_name(args.level)
    cls = load_brain_class(args.brain_file, name)
    nickname = (cls.__doc__ or "").strip().splitlines()[0].strip() if cls.__doc__ else name
    print(f"\n===== {name}: {nickname} =====")
    print("loading your 50 demos...")
    train, test = van_data.load_demos()
    clean = [{k: v for k, v in d.items() if not k.startswith("_")} for d in train]

    print(f"{name} is learning from {len(train)} demos...")
    start = time.time()
    brain = cls(clean)
    print(f"  done in {time.time() - start:.1f} s")
    driver = Driver(brain)
    sim = Sim()

    stage = "the quiz"
    spot_now = 1
    try:
        quiz_err = []
        for spot_now, demo in enumerate(test, start=1):
            quiz_err.append(quiz(driver, demo)[1])
        quiz_err = np.mean(quiz_err, axis=0)
        stage = "the solo run"
        runs = []
        for spot_now, demo in enumerate(test, start=1):
            runs.append(solo_run(driver, sim, demo))
    except Exception as e:
        print(f"\nYour brain crashed during {stage} on test spot {spot_now}:\n")
        if isinstance(e, BrainError):
            print(f"  {e}\n")
        else:
            traceback.print_exc()
        sys.exit(1)

    print("\nQUIZ (brain sees the real arm, guesses your next move). Average miss per joint:")
    print("  " + "   ".join(f"{s} {e:.1f}" for s, e in zip(SHORT, quiz_err)) + f"   ->  {quiz_err.mean():.1f} avg")

    print("\nSOLO RUN (brain drives the sim arm by itself):")
    for i, (demo, run) in enumerate(zip(test, runs), start=1):
        mark = "WIN " if run["win"] else "miss"
        extra = "   (and the gripper went through the table)" if run["through_table"] else ""
        print(f"  spot {i}  van at ({demo['van'][0]:5.1f}, {demo['van'][1]:5.1f}) cm   {mark}  {run['outcome']}{extra}")
    solo_err = float(np.mean([r["joint_error"].mean() for r in runs]))
    vans = sum(r["win"] for r in runs)
    print(f"  joints were off from your real runs by {solo_err:.1f} deg on average")
    ms = 1000 * float(np.mean(driver.seconds))
    print(f"\nthinking speed: {ms:.2f} ms per frame (the real robot gives you 33 ms)")
    print(f"\nSCORE: {vans}/5 vans in the box")

    RESULTS.mkdir(exist_ok=True)
    scores = load_scores()
    scores[name] = {"nickname": nickname, "vans": vans, "quiz": float(quiz_err.mean()), "solo": solo_err,
                    "ms_per_frame": ms, "when": datetime.datetime.now().isoformat(timespec="seconds")}
    SCOREBOARD.write_text(json.dumps(scores, indent=2))
    print_scores(scores, highlight=name)

    graph = RESULTS / f"{name.lower()}.png"
    make_graph(graph, name, nickname, test, runs, args.spot, scores)
    print(f"\ngraph: {graph}")
    opened = [graph]
    net = getattr(brain, "net", None)
    if net is not None and hasattr(net, "modules"):
        try:
            import draw_net

            net_pic = RESULTS / f"{name.lower()}_net.png"
            params = list(inspect.signature(brain.act).parameters)
            draw_net.draw_net(net, net_pic, title=f"{name}: {nickname}", params=params)
            print(f"net picture: {net_pic}")
            opened.append(net_pic)
        except Exception as e:
            print(f"(couldn't draw the net: {e})")
    if not args.no_video:
        video = RESULTS / f"{name.lower()}_spot{args.spot}.mp4"
        print("making the video...")
        make_video(video, name, sim, test[args.spot - 1], runs[args.spot - 1], args.spot)
        print(f"video: {video}")
        opened.append(video)
    if not args.no_open and sys.platform == "darwin":
        subprocess.run(["open", *map(str, opened)], check=False)


if __name__ == "__main__":
    main()
