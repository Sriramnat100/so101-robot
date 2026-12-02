# 05_face_tracker.py
# The robot watches you through your MacBook camera and turns to follow your face.
# Move left -> it pans left. Duck down -> it looks down.
#
# Run it:
#   conda activate lerobot
#   python 05_face_tracker.py
# (First run: macOS asks to let your terminal use the camera. Say yes, then run it again.)
#
# ===================== STUFF YOU CAN'T GUESS =====================
#
# --- camera (OpenCV) ---
#   import cv2
#
#   # open a camera. 0 or 1: one is your MacBook camera, the other is your iPhone
#   cap = cv2.VideoCapture(1)
#
#   # grab ONE picture. ok is False if it failed
#   ok, frame = cap.read()
#
#   # the picture's size: (height, width, 3), e.g. (720, 1280, 3)
#   frame.shape
#
#   # mirror the picture, like a selfie. Gives you back a NEW picture
#   cv2.flip(frame, 1)
#
#   # shrink the picture so face finding runs faster. Gives you back a NEW picture
#   cv2.resize(frame, (640, 360))
#
#   # close the camera when you're done
#   cap.release()
#
# --- the face-finding AI (already installed, comes with OpenCV) ---
#   # load the face finder
#   detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
#
#   # make a black & white copy (the face finder wants black & white)
#   gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#
#   # find faces. You get back every face it found, each one as (x, y, w, h):
#   #   x, y = top-left corner of the box, in pixels (y counts DOWN from the top)
#   #   w, h = box width and height
#   # It's empty if it sees no face.
#   faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
#
# --- showing a window ---
#   # draw a green box from corner (x1, y1) to corner (x2, y2), 2 pixels thick
#   cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#
#   # show the picture in a window called "tracker"
#   cv2.imshow("tracker", frame)
#
#   # REQUIRED after imshow, or the window never updates.
#   # Also tells you which key was pressed, e.g. key == ord("q")
#   key = cv2.waitKey(1)
#
#   # close the windows
#   cv2.destroyAllWindows()
#
# --- robot (you already know these) ---
#   # the 3D arm. Test on it first!
#   from sim_follower import SimFollower
#
#   # you can send just these two joints; the others hold still
#   follower.send_action({"shoulder_pan.pos": ..., "wrist_flex.pos": ...})
#
#   # safe-ish ranges: shoulder_pan about -60 to 60, wrist_flex about -40 to 40
#
# ============================ LEVELS ============================
#
# Level 1: a live camera window with a green box around your face. (No robot yet.)
# Level 2: print where your face is as a number: -1 = left edge, 0 = middle, +1 = right edge.
# Level 3: hook up the sim follower so it pans left/right with you.
#          (Does it turn the right way? If not, how do you flip it?)
# Level 4: add up/down with wrist_flex, so it nods with you.
# Bonus:   - It's probably jittery. Make it smooth.
#          - When it can't see a face, make it slowly look around, searching for you.
#
# ============================ SAFETY ============================
#   - Sim first. Real arm only after Level 3 works in sim.
#   - Real arm: clamp the base, keep your hands away from it while it's running.
#
# ===================== YOUR CODE STARTS HERE =====================




import cv2
import time
from sim_follower import SimFollower
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

cap = cv2.VideoCapture(1)         
time.sleep(1)

ok, frame = cap.read()
if (ok):
    print("picture taken")           

cv2.imshow("tracker", frame)
cv2.waitKey(0)

cv2.flip(frame, 1)          
cv2.resize(frame, (640, 360))   
cap.release()  

print(frame.shape)



time.sleep(2)
# load the face finder
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# make a black & white copy (the face finder wants black & white)
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

cv2.imshow("tracker", gray)
cv2.waitKey(0)

print("finished up grey scale")
# find faces. You get back every face it found, each one as (x, y, w, h):
#   x, y = top-left corner of the box, in pixels (y counts DOWN from the top)
#   w, h = box width and height
# It's empty if it sees no face.
faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=8, minSize=(80, 80))


# 1. configs: settings only (which port, which calibration file)
follower_config = SO101FollowerConfig(port="/dev/tty.usbmodem5B7B0168581", id="my_follower")
leader_config = SO101LeaderConfig(port="/dev/tty.usbmodem5B7B0159741", id="my_leader")


# 2. the actual arms, built from those configs
follower = SimFollower()
leader = SO101Leader(leader_config)



leader.connect()
follower.connect()





if (len(faces) != 0):
    

    x1, y1, width, height = faces[0]

    x2, y2 = x1 + width, y1 + height


    xMiddle = x1 + width / 2
    yMiddle = y1 + height / 2

    
    # # draw a green box from corner (x1, y1) to corner (x2, y2), 2 pixels thick
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # show the picture in a window called "tracker"
    cv2.imshow("tracker", frame)

    # REQUIRED after imshow, or the window never updates.
    # Also tells you which key was pressed, e.g. key == ord("q")
    key = cv2.waitKey(0)

    
    # finding delta from middle
    xDelta = xMiddle - 960

    if (xDelta < 0):
        




    print("done")