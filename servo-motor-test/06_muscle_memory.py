# 06_muscle_memory.py
# Teach the robot a move by hand, then watch it do the move on its own.
# You wiggle the leader for a few seconds -> the follower plays it back by itself.
#
# Why it's cool: this is the heart of lerobot-record. A "dataset" is basically
# a long list of the leader's positions, grabbed many times a second.
# Training a robot brain = teaching it to spit out that list without you.
#
# Run it:
#   conda activate ~/miniconda3/envs/lerobot
#   python 06_muscle_memory.py
#
# ===================== STUFF YOU CAN'T GUESS =====================
#
# --- ports + ids (the id picks which calibration file gets loaded) ---
#   follower: port="/dev/tty.usbmodem5B7B0168581", id="my_follower"   (12V, "...81")
#   leader:   port="/dev/tty.usbmodem5B7B0159741", id="my_leader"     (5V,  "...41")
#
# --- sim or real follower (same functions, swap one line) ---
#   follower = SimFollower()
#   follower = SO101Follower(SO101FollowerConfig(port=..., id=...))
#
# --- leader ---
#   # torque stays OFF, so you can move it by hand
#   leader.connect()
#   # where the leader is right now
#   leader.get_action()   -> {"shoulder_pan.pos": 12.3, ..., "gripper.pos": 40.0}
#
# --- follower ---
#   # torque ON, it holds its pose
#   follower.connect()
#   # "go to these positions NOW" (returns right away, doesn't wait for the arm)
#   # the servos move as fast as they can, so a BIG jump between two sends = a violent move
#   follower.send_action(some_dict)
#   # torque OFF, the arm goes limp
#   follower.disconnect()
#
# ============================ LEVELS ============================
#
# Level 1: record. For 5 seconds, grab the leader's position about 30 times a second
#          and keep every one. Print how many you got.
# Level 2: play it back on the follower, at the same speed you recorded it.
# Level 3: remix it. Pick one:
#          - backwards
#          - 2x speed, or slow-mo
#          - loop it 3 times
# Level 4: save the recording to a file. Run the script again later and replay it
#          without touching the leader. (That file is your first dataset.)
# Bonus:   - the follower copies you live WHILE you record (teleop + record = lerobot-record)
#          - a "3.. 2.. 1.. GO" countdown before recording starts
#
# ============================ SAFETY ============================
#   - Sim first. Real arm only after Level 2 works in sim.
#   - Playback starts by jumping straight to your FIRST recorded pose.
#     Easy fix: start AND end your move with the leader folded at rest.
#     Then there's no jump at the start, and nothing flops when it disconnects.
#   - Clamp the follower's base. Hands off it while it plays.
#
# ===================== YOUR CODE STARTS HERE =====================


import time
from sim_follower import SimFollower
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

# 1. configs: settings only (which port, which calibration file)
follower_config = SO101FollowerConfig(port="/dev/tty.usbmodem5B7B0168581", id="my_follower")
leader_config = SO101LeaderConfig(port="/dev/tty.usbmodem5B7B0159741", id="my_leader")


# 2. the actual arms, built from those configs
follower = SO101Follower(follower_config)
leader = SO101Leader(leader_config)

leader.connect()
follower.connect()

leaderPositions = []

user = int(input("how many seconds do u wanna record for? "))

for n in range(3, 0, -1):
    print(n, end="\r", flush=True)
    time.sleep(1)
print("GO!     ")


start = time.time()
while (time.time() - start < user):

    print(f"{round(user - (time.time() - start), 1)}s left   ", end="\r", flush=True)
    currAction = leader.get_action()
    leaderPositions.append(currAction)


    time.sleep(0.00833333333)


time.sleep(3)
for n in range(3, 0, -1):
    print(n, end="\r", flush=True)
    time.sleep(1)
print("sim on ")


for position in leaderPositions:
    follower.send_action(position)
    time.sleep(0.00833333333)






follower.disconnect()