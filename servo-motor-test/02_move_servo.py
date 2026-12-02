# 00_example_move.py
# A tiny "hello world" for the follower arm.
# It connects, prints where every joint is, opens the gripper a little,
# bends the wrist a little, puts both back, then lets go.
#
# Before running: put the arm in the middle pose (upside-down L) and hold it.
# Run it from this folder:
#   conda activate lerobot
#   python 00_example_move.py

import time

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

# 1. Describe the robot: which USB port, and which calibration file (by id).
config = SO101FollowerConfig(
    port="/dev/tty.usbmodem5B7B0168581",  # the follower servo driver ("...81")
    id="my_follower",  # loads the calibration you just made
)
robot = SO101Follower(config)

# 2. Connect. This turns torque ON, so the arm goes stiff and holds its pose.
robot.connect()

# 3. Read where every joint is right now.
#    Arm joints are in degrees. The gripper is 0 (closed) to 100 (open).
obs = robot.get_observation()
for name, value in obs.items():
    print(f"{name:20s} {value:7.1f}")


shoulder_start = obs["shoulder_pan.pos"]


# 4. Gripper: open it 20 more, wait, then put it back.
n = input("\nEnter how many times you want to wave")
for i in range(int(n)):
    robot.send_action({"shoulder_pan.pos": -100})
    time.sleep(2)


    robot.send_action({
        "gripper.pos": 100,
        "wrist_flex.pos": 0,
    })

    time.sleep(1)

    robot.send_action({
            "gripper.pos": 0,
            "wrist_flex.pos": 70,
        })


    time.sleep(1)

    robot.send_action({"shoulder_pan.pos": 100})
   

    time.sleep(1)

    robot.send_action({
            "gripper.pos": 100,
            "wrist_flex.pos": 0,
        })
    
    time.sleep(1)

    robot.send_action({
            "gripper.pos": 0,
            "wrist_flex.pos": 70,
        })

    time.sleep(1)

    




time.sleep(1)
time.sleep(1)


input("Hold the arm with your hand, then press Enter to release it...")
robot.disconnect()
print("Done.")