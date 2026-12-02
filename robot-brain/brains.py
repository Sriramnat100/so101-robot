# brains.py: your robot brains go here.
# Grade one with:  python judge.py 0   (or 1, 2, ...)
#   Level0 = Statue, Level1 = Parrot, Level2 = Average Parrot

import numpy as np


class Level0:
    """Statue"""

    def __init__(self, demos):
        # nothing to learn
        pass

    def act(self, state, t):
        # "go where you already are" = don't move
        return state


class Level1:
    """Parrot"""

    def __init__(self, demos):
        # keep the recordings so act() can replay one
        self.demos = demos

    def act(self, state, t, recording):
        # replay one recording row by row; stay put once it runs out
        if (recording >= len(self.demos)):
            return state

        nthRecording = self.demos[recording]["action"]

        if (t >= len(nthRecording)):
            return state

        else:
            return nthRecording[t]
        

class Level2:
    """Average Parrot"""

    def __init__(self, demos):
        self.t2Total = {}

        #creating a t value to average value data set
        for recording in demos:
            recordingActions = recording["action"]
            for tValues in range(len(recordingActions)):

                currentPan = recordingActions[tValues][0]
                currentLift = recordingActions[tValues][1]
                currentElbow = recordingActions[tValues][2]
                currentW_flex = recordingActions[tValues][3]
                currentW_roll = recordingActions[tValues][4]
                currentGrip = recordingActions[tValues][5]

                if (tValues not in self.t2Total):
                    self.t2Total[tValues] = {
                        "pan": currentPan,
                        "lift": currentLift,
                        "elbow": currentElbow,
                        "w_flex": currentW_flex,
                        "w_roll": currentW_roll,
                        "grip": currentGrip,
                        "total": 1
                    }

                else:
                    self.t2Total[tValues]["pan"] += currentPan
                    self.t2Total[tValues]["lift"] += currentLift
                    self.t2Total[tValues]["elbow"] += currentElbow
                    self.t2Total[tValues]["w_flex"] += currentW_flex
                    self.t2Total[tValues]["w_roll"] += currentW_roll
                    self.t2Total[tValues]["grip"] += currentGrip
                    self.t2Total[tValues]["total"] += 1

        print(self.t2Total)

        # #averaging out everything now

        self.t2Average = {}
        for time in self.t2Total:
            currentState = self.t2Total[time]
            currentTotal = currentState["total"]
            self.t2Average[time] = {}
            updatedState = self.t2Average[time]

            #updating current settings right now 
            updatedState["pan"] = currentState["pan"] / currentTotal
            updatedState["lift"] = currentState["lift"] / currentTotal
            updatedState["elbow"] = currentState["elbow"] / currentTotal
            updatedState["w_flex"] = currentState["w_flex"] / currentTotal
            updatedState["w_roll"] = currentState["w_roll"] / currentTotal
            updatedState["grip"] = currentState["grip"] / currentTotal

        print(self.t2Average)




        

    def act(self, state, t):
        if (t in self.t2Average):
            currentRow = self.t2Average[t]
            pan = currentRow["pan"]
            lift = currentRow["lift"]
            elbow = currentRow["elbow"]
            w_flex = currentRow["w_flex"]
            w_roll = currentRow["w_roll"]
            grip = currentRow["grip"]
            return np.array([pan, lift, elbow, w_flex, w_roll, grip])
        else:
            return state


# Level3 goes here
class Level3:
    """Lookup"""

    def __init__(self, demos):
        self.state2Action = []

        for recording in demos:

            numTs = len(recording["state"])

            for t in range(numTs):

                currentState = recording["state"][t]
                currentAction = recording["action"][t]

                self.state2Action.append((currentState, currentAction, t))



    def distance(self, a, b, tA, tB, timeWeight=0.5):
        # L1 distance: add up how far off each of the 6 joints is
        total = 0
        for joint in range(6):
            total += abs(a[joint] - b[joint])
        # penalty for being far apart in time: 0.5 per frame by default
        total += timeWeight * abs(tA - tB)
        return total

    def act(self, state, t):
        # runs 30 times a second:
        # find the state row closest to "state", return the action from that same row
        smallestDist = float("inf")
        smallestAction = self.state2Action[0][0]

        for currState, currAction, currTime in self.state2Action:
            currDist = self.distance(state, currState, t, currTime)
            if (currDist < smallestDist):
                smallestAction = currAction
                smallestDist = currDist
            
        
        return smallestAction


# ---------------------------------------------------------------------------
# Playground: only runs when YOU run  python brains.py
# (the judge skips everything below this line)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
       # ---- Level3 test: 2 fake recordings with state AND action ----
    lookup_demos = [
        # recording 0: van on the right
        {"episode": 0,
         "state": np.array([
            [ 0, -90, 90, 70, 0,  2],
            [ 1, -89, 89, 70, 0,  5],
            [ 3, -86, 86, 69, 0, 15],
            [ 6, -81, 82, 67, 0, 35],
         ], dtype=float),
         "action": np.array([
            [ 2, -88, 88, 70, 0, 10],
            [ 5, -84, 84, 68, 0, 30],
            [ 8, -78, 80, 66, 0, 45],
            [10, -72, 76, 64, 0, 45],
         ], dtype=float)},
        # recording 1: van on the left
        {"episode": 1,
         "state": np.array([
            [ 0, -90, 90, 70, 0,  2],
            [-1, -89, 89, 70, 0,  6],
            [-4, -85, 86, 69, 1, 18],
            [-8, -80, 82, 67, 2, 38],
         ], dtype=float),
         "action": np.array([
            [ -2, -88, 88, 70, 0, 10],
            [ -6, -83, 85, 68, 1, 30],
            [-10, -77, 81, 66, 2, 45],
            [-14, -70, 77, 64, 2, 45],
         ], dtype=float)},
    ]

    brain3 = Level3(lookup_demos)

    # same example as in chat: closest is recording 0, t=3
    print(brain3.act(np.array([5, -82, 83, 68, 0, 30], dtype=float), 0), "  should be [ 10 -72 76 64 0 45]")
    # closest is recording 1, t=3
    print(brain3.act(np.array([-7, -81, 83, 67, 2, 35], dtype=float), 0), "  should be [-14 -70 77 64 2 45]")
    # arm at rest: BOTH recordings match perfectly. which one did yours pick?
    print(brain3.act(np.array([0, -90, 90, 70, 0, 2], dtype=float), 0), "  should be [2 ...] or [-2 ...]")