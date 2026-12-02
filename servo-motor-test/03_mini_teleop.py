# 03_mini_teleop.py
# Goal: your own version of lerobot-teleoperate.
# You move the leader by hand -> the follower copies it.
#
# Run it:
#   conda activate lerobot
#   python 03_mini_teleop.py
#
# ======================== USEFUL FUNCTIONS ========================
#
# --- imports ---
#   import time
#   from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
#   from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
#
# --- ports + ids (the id picks which calibration file gets loaded) ---
#   follower: port="/dev/tty.usbmodem5B7B0168581", id="my_follower"   (12V, "...81")
#   leader:   port="/dev/tty.usbmodem5B7B0159741", id="my_leader"     (5V,  "...41")
#
# --- leader (the one you move by hand) ---
#   SO101LeaderConfig(port=..., id=...)   -> a config
#   SO101Leader(config)                   -> the leader object
#   leader.connect()                      -> torque stays OFF, so you can still move it
#   leader.get_action()                   -> {"shoulder_pan.pos": 12.3, ..., "gripper.pos": 40.0}
#   leader.disconnect()
#
# --- follower (the one that copies) ---
#   SO101FollowerConfig(port=..., id=...) -> a config
#   SO101Follower(config)                 -> the follower object
#   follower.connect()                    -> torque ON, it holds its pose
#   follower.get_observation()            -> same kind of dict: where the follower is right now
#   follower.send_action(some_dict)       -> "go to these positions" (returns right away, doesn't wait)
#   follower.disconnect()                 -> torque OFF, the arm goes limp
#
# ============================ LEVELS ==============================
#
# Level 1: copy leader -> follower about 60 times a second.
#          Ctrl+C stops it and disconnects BOTH arms.
# Level 2: print how many loops per second you ACTUALLY get.
# Level 3: pick one:
#          - mirror: follower pans the opposite way from the leader
#          - slow-mo: each loop, follower only moves 20% of the way toward the leader
#          - copycat: follower copies you 1 second late
#
# ============================ SAFETY ==============================
#   - Clamp both bases.
#   - Start both arms in the same pose. The follower jumps to the leader instantly.
#   - Before Ctrl+C, use the leader to fold the follower back to rest.
#     It goes limp when it disconnects.
#
# ===================== YOUR CODE STARTS HERE ======================

import time
from sim_follower import SimFollower
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

# 1. configs: settings only (which port, which calibration file)
follower_config = SO101FollowerConfig(port="/dev/tty.usbmodem5B7B0168581", id="my_follower")
leader_config = SO101LeaderConfig(port="/dev/tty.usbmodem5B7B0159741", id="my_leader")


# 2. the actual arms, built from those configs
follower = SimFollower()
leader = SO101Leader(leader_config)



leader.connect()
follower.connect()



while(True):

    leaderAction = leader.get_action()
    for i in leaderAction:
        leaderAction[i] *= -1
            
    time.sleep(0.00833333333)


    
    follower.send_action(leaderAction)
    time.sleep(0.00833333333)
    


    
    

leader.disconnect()