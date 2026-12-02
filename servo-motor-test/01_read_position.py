import time
from datetime import datetime, timedelta
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from collections import deque




# 1. Describe the robot: which USB port, and which calibration file (by id).
config = SO101FollowerConfig(
    port="/dev/tty.usbmodem5B7B0168581",  # the follower servo driver ("...81")
    id="my_follower",  # loads the calibration you just made
)
robot = SO101Follower(config)

# 2. Connect. This turns torque ON, so the arm goes stiff and holds its pose.
robot.connect()

#Disbling torque
robot.bus.disable_torque()

#3. Getting position values of robot 


history = deque(maxlen=31)

history.append(robot.get_observation())    # add the newest each loop


def print_positions(obs):
    for name, value in obs.items():
            print(f"{name:20s} {value:7.1f}")


iteration = 0

while (True):  
    currObs = robot.get_observation()  
    currentTime = datetime.now()


    history.append(currObs)
    

    if (history[0] == history[-1]):

        print(f"_________{iteration}_____________________________")
        iteration += 1
        print_positions(currObs)

        while (robot.get_observation() == currObs):
            continue

    time.sleep(0.1)


robot.disconnect()
print("Done.")