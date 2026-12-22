# brains.py: your robot brains go here.
# Grade one with:  python judge.py 0   (or 1, 2, ...)
#   Level0 = Statue, Level1 = Parrot, Level2 = Average Parrot

import numpy as np
import torch
import torch.nn as nn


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

    
class Level4:
    """Neural Net"""

    def __init__(self, demos):
        # step 1: stack every state row into one table, every action row into another
        # step 2: build the net
        # step 3: train it


        self.states = []
        self.actions = []
        self.tValues = []
        for recording in demos:

            numTs = len(recording["state"])

            for t in range(numTs):

                currentState = recording["state"][t]
                currentAction = recording["action"][t]
                

                self.states.append(currentState)
                self.actions.append(currentAction)
                self.tValues.append(t)

        self.states = np.array(self.states)
        self.actions = np.array(self.actions)
        self.tValues = np.array(self.tValues)




        # step 2: build the net
        self.net = nn.Sequential(
            nn.Linear(7, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 6),
        )

        # tables → tensors, divided by 100 so the numbers are small (about −1 to 1); nets like small numbers
        X = torch.tensor(self.states, dtype=torch.float32) / 100
        Y = torch.tensor(self.actions, dtype=torch.float32) / 100
        Z = torch.tensor(self.tValues, dtype=torch.float32) / 600
        X = torch.column_stack([X, Z])

        # how to score a guess: the average miss, same idea as the judge's joint miss
        lossFn = nn.L1Loss()

        # the thing that nudges the weights; lr = how big each nudge is
        optimizer = torch.optim.Adam(self.net.parameters(), lr=0.001)


        for i in range(10000):

            noisyX = X.clone()
            noisyX[:, :6] += torch.randn_like(noisyX[:, :6]) * 0.03   # ~3° of random jiggle on the 6 joints (not t)
            guess = self.net(noisyX)        # 1. guess, for every row at once
            loss = lossFn(guess, Y)    # 2. check: how far off
            optimizer.zero_grad()      # 3a. clear last step's blame
            loss.backward()            # 3b. blame: which way should each weight move
            optimizer.step()           # 4. nudge every weight

            if ((i % 100) == 0):
                print(i, loss.item() * 100)

        
    def act(self, state, t):
        # step 4: ask the net
        # numpy → tensor
        state2Tesnor = torch.tensor(state, dtype=torch.float32) / 100
        t2Tensor = torch.tensor(t, dtype=torch.float32) / 600

        state2Tesnor = torch.cat([state2Tesnor, t2Tensor.reshape(1)])

        guess = self.net(state2Tesnor)

        updated = guess * 100



        # tensor → numpy (detach = "stop remembering the math for blame, I'm just using the answer")
        return updated.detach().numpy()

    
class Bonus2:
    """Net + Eyes"""

    def __init__(self, demos):
        # step 1: stack every state row into one table, every action row into another
        # step 2: build the net
        # step 3: train it


        self.states = []
        self.actions = []
        self.tValues = []
        self.vanValues = []

        for recording in demos:

            numTs = len(recording["state"])
            vanPosition = recording["van"]

            for t in range(numTs):

                currentState = recording["state"][t]
                currentAction = recording["action"][t]
                

                self.states.append(currentState)
                self.actions.append(currentAction)
                self.tValues.append(t)
                self.vanValues.append(vanPosition)

        self.states = np.array(self.states)
        self.actions = np.array(self.actions)
        self.tValues = np.array(self.tValues)
        self.vanValues = np.array(self.vanValues)



        # step 2: build the net
        self.net = nn.Sequential(
            nn.Linear(9, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 6),
        )

        # tables → tensors, divided by 100 so the numbers are small (about −1 to 1); nets like small numbers
        X = torch.tensor(self.states, dtype=torch.float32) / 100
        Y = torch.tensor(self.actions, dtype=torch.float32) / 100
        Z = torch.tensor(self.tValues, dtype=torch.float32) / 600
        V = torch.tensor(self.vanValues, dtype=torch.float32) / 30
        X = torch.column_stack([X, Z, V])

        # how to score a guess: the average miss, same idea as the judge's joint miss
        lossFn = nn.L1Loss()

        # the thing that nudges the weights; lr = how big each nudge is
        optimizer = torch.optim.Adam(self.net.parameters(), lr=0.001)


        for i in range(10000):

            noisyX = X.clone()
            noisyX[:, :6] += torch.randn_like(noisyX[:, :6]) * 0.03   # ~3° of random jiggle on the 6 joints (not t)
            guess = self.net(noisyX)        # 1. guess, for every row at once
            loss = lossFn(guess, Y)    # 2. check: how far off
            optimizer.zero_grad()      # 3a. clear last step's blame
            loss.backward()            # 3b. blame: which way should each weight move
            optimizer.step()           # 4. nudge every weight

            if ((i % 100) == 0):
                print(i, loss.item() * 100)
        

    def act(self, state, t, van):
        # step 4: ask the net
        # numpy → tensor
        state2Tesnor = torch.tensor(state, dtype=torch.float32) / 100
        t2Tensor = torch.tensor(t, dtype=torch.float32) / 600
        van2Tensor = torch.tensor(van, dtype=torch.float32) / 30

        state2Tesnor = torch.cat([state2Tesnor, t2Tensor.reshape(1), van2Tensor])

        guess = self.net(state2Tesnor)

        updated = guess * 100



        # tensor → numpy (detach = "stop remembering the math for blame, I'm just using the answer")
        return updated.detach().numpy()

class Bonus3:
    """Easy version as it has drop and open positions in the neural network """
    def __init__(self, demos):
        # step 1: stack every state row into one table, every action row into another
        # step 2: build the net
        # step 3: train it


        self.states = []
        self.actions = []
        self.tValues = []
        self.grabPoses = []
        self.dropPoses = []

        for recording in demos:

            numTs = len(recording["state"])
            grabPose = recording["grab_pose"]
            dropPose = recording["drop_pose"]

            for t in range(numTs):

                currentState = recording["state"][t]
                currentAction = recording["action"][t]
                

                

                self.states.append(currentState)
                self.actions.append(currentAction)
                self.tValues.append(t)
                self.grabPoses.append(grabPose)
                self.dropPoses.append(dropPose)

        self.states = np.array(self.states)
        self.actions = np.array(self.actions)
        self.tValues = np.array(self.tValues)
        self.grabPoses = np.array(self.grabPoses)
        self.dropPoses = np.array(self.dropPoses)



        # step 2: build the net
        self.net = nn.Sequential(
            nn.Linear(19, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 6),
        )

        # tables → tensors, divided by 100 so the numbers are small (about −1 to 1); nets like small numbers
        X = torch.tensor(self.states, dtype=torch.float32) / 100
        Y = torch.tensor(self.actions, dtype=torch.float32) / 100
        Z = torch.tensor(self.tValues, dtype=torch.float32) / 600
        V = torch.tensor(self.grabPoses, dtype=torch.float32) / 100
        Q = torch.tensor(self.dropPoses, dtype=torch.float32) / 100
        X = torch.column_stack([X, Z, V, Q])

        # how to score a guess: the average miss, same idea as the judge's joint miss
        lossFn = nn.L1Loss()

        # the thing that nudges the weights; lr = how big each nudge is
        optimizer = torch.optim.Adam(self.net.parameters(), lr=0.001)


        for i in range(10000):

            noisyX = X.clone()
            noisyX[:, :6] += torch.randn_like(noisyX[:, :6]) * 0.03   # ~3° of random jiggle on the 6 joints (not t)
            guess = self.net(noisyX)        # 1. guess, for every row at once
            loss = lossFn(guess, Y)    # 2. check: how far off
            optimizer.zero_grad()      # 3a. clear last step's blame
            loss.backward()            # 3b. blame: which way should each weight move
            optimizer.step()           # 4. nudge every weight

            if ((i % 100) == 0):
                print(i, loss.item() * 100)
        

    def act(self, state, t, grab_pose, drop_pose):        # step 4: ask the net
        # numpy → tensor
        state2Tesnor = torch.tensor(state, dtype=torch.float32) / 100
        t2Tensor = torch.tensor(t, dtype=torch.float32) / 600
        grab2Tensor = torch.tensor(grab_pose, dtype=torch.float32) / 100
        drop2Tensor = torch.tensor(drop_pose, dtype=torch.float32) / 100

        state2Tesnor = torch.cat([state2Tesnor, t2Tensor.reshape(1), grab2Tensor, drop2Tensor])

        guess = self.net(state2Tesnor)

        updated = guess * 100



        # tensor → numpy (detach = "stop remembering the math for blame, I'm just using the answer")
        return updated.detach().numpy()


class Bonus3_5:
    """Bonus 3 + weighted gripper rows"""
    # Claude wrote this one: an exact copy of Bonus3. The only change is the weighted loss.
    # Every change is marked "NEW in 3.5". Grade it with:  python judge.py bonus3.5

    def __init__(self, demos):
        self.states = []
        self.actions = []
        self.tValues = []
        self.grabPoses = []
        self.dropPoses = []

        for recording in demos:

            numTs = len(recording["state"])
            grabPose = recording["grab_pose"]
            dropPose = recording["drop_pose"]

            for t in range(numTs):

                currentState = recording["state"][t]
                currentAction = recording["action"][t]

                self.states.append(currentState)
                self.actions.append(currentAction)
                self.tValues.append(t)
                self.grabPoses.append(grabPose)
                self.dropPoses.append(dropPose)

        self.states = np.array(self.states)
        self.actions = np.array(self.actions)
        self.tValues = np.array(self.tValues)
        self.grabPoses = np.array(self.grabPoses)
        self.dropPoses = np.array(self.dropPoses)

        self.net = nn.Sequential(
            nn.Linear(19, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 6),
        )

        X = torch.tensor(self.states, dtype=torch.float32) / 100
        Y = torch.tensor(self.actions, dtype=torch.float32) / 100
        Z = torch.tensor(self.tValues, dtype=torch.float32) / 600
        V = torch.tensor(self.grabPoses, dtype=torch.float32) / 100
        Q = torch.tensor(self.dropPoses, dtype=torch.float32) / 100
        X = torch.column_stack([X, Z, V, Q])

        # NEW in 3.5: find the important rows: the gripper is told to go far from where it is now.
        # Those are the moments you open or close it. Measured: more than 20 apart on about
        # 19 rows per demo (4% of all rows).
        gripperGap = np.abs(self.actions[:, 5] - self.states[:, 5])
        importantRows = gripperGap > 20

        # NEW in 3.5: a normal row counts 1, an important row counts 20.
        rowWeights = np.where(importantRows, 20.0, 1.0)
        W = torch.tensor(rowWeights, dtype=torch.float32)
        print(f"important rows: {importantRows.sum()} of {len(importantRows)}, each counts x20")

        optimizer = torch.optim.Adam(self.net.parameters(), lr=0.001)

        for i in range(10000):

            noisyX = X.clone()
            noisyX[:, :6] += torch.randn_like(noisyX[:, :6]) * 0.03
            guess = self.net(noisyX)

            # NEW in 3.5: the miss on each row (averaged over its 6 joints)
            rowMiss = (guess - Y).abs().mean(dim=1)
            # NEW in 3.5: multiply each row's miss by its weight, then take the weighted average.
            # (So this printed loss will look higher than Bonus 3's: the hard rows count more now.)
            loss = (rowMiss * W).sum() / W.sum()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if ((i % 100) == 0):
                print(i, loss.item() * 100)

    def act(self, state, t, grab_pose, drop_pose):
        state2Tesnor = torch.tensor(state, dtype=torch.float32) / 100
        t2Tensor = torch.tensor(t, dtype=torch.float32) / 600
        grab2Tensor = torch.tensor(grab_pose, dtype=torch.float32) / 100
        drop2Tensor = torch.tensor(drop_pose, dtype=torch.float32) / 100

        state2Tesnor = torch.cat([state2Tesnor, t2Tensor.reshape(1), grab2Tensor, drop2Tensor])

        guess = self.net(state2Tesnor)

        updated = guess * 100

        return updated.detach().numpy()


class Bonus3_6:
    """Bonus 3 + skip the still start"""
    # Claude wrote this one: an exact copy of Bonus3 (no weights). The only change: each demo's
    # sitting-still frames at the start are skipped, and time restarts at 0 on the first frame
    # you moved. Every change is marked "NEW in 3.6". Grade it with:  python judge.py bonus3.6

    def __init__(self, demos):
        self.states = []
        self.actions = []
        self.tValues = []
        self.grabPoses = []
        self.dropPoses = []

        for recording in demos:

            numTs = len(recording["state"])
            grabPose = recording["grab_pose"]
            dropPose = recording["drop_pose"]
            # NEW in 3.6: the first frame where you moved the arm (about 64 frames = 2 s in, on average)
            startMoving = recording["start_moving"]

            # NEW in 3.6: start the loop at startMoving instead of 0, so the still frames are skipped
            for t in range(startMoving, numTs):

                currentState = recording["state"][t]
                currentAction = recording["action"][t]

                self.states.append(currentState)
                self.actions.append(currentAction)
                # NEW in 3.6: time restarts at 0 on the first kept frame, so "t = 0" means "go now"
                self.tValues.append(t - startMoving)
                self.grabPoses.append(grabPose)
                self.dropPoses.append(dropPose)

        self.states = np.array(self.states)
        self.actions = np.array(self.actions)
        self.tValues = np.array(self.tValues)
        self.grabPoses = np.array(self.grabPoses)
        self.dropPoses = np.array(self.dropPoses)

        self.net = nn.Sequential(
            nn.Linear(19, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 6),
        )

        X = torch.tensor(self.states, dtype=torch.float32) / 100
        Y = torch.tensor(self.actions, dtype=torch.float32) / 100
        Z = torch.tensor(self.tValues, dtype=torch.float32) / 600
        V = torch.tensor(self.grabPoses, dtype=torch.float32) / 100
        Q = torch.tensor(self.dropPoses, dtype=torch.float32) / 100
        X = torch.column_stack([X, Z, V, Q])

        lossFn = nn.L1Loss()
        optimizer = torch.optim.Adam(self.net.parameters(), lr=0.001)

        for i in range(10000):

            noisyX = X.clone()
            noisyX[:, :6] += torch.randn_like(noisyX[:, :6]) * 0.03
            guess = self.net(noisyX)
            loss = lossFn(guess, Y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if ((i % 100) == 0):
                print(i, loss.item() * 100)

    def act(self, state, t, grab_pose, drop_pose):
        state2Tesnor = torch.tensor(state, dtype=torch.float32) / 100
        t2Tensor = torch.tensor(t, dtype=torch.float32) / 600
        grab2Tensor = torch.tensor(grab_pose, dtype=torch.float32) / 100
        drop2Tensor = torch.tensor(drop_pose, dtype=torch.float32) / 100

        state2Tesnor = torch.cat([state2Tesnor, t2Tensor.reshape(1), grab2Tensor, drop2Tensor])

        guess = self.net(state2Tesnor)

        updated = guess * 100

        return updated.detach().numpy()


# ---------------------------------------------------------------------------
# Playground: only runs when YOU run  python brains.py
# (the judge skips everything below this line)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from van_data import load_demos
    real_demos, real_test = load_demos()
    brain4 = Level4(real_demos)

    # PyTorch wants a "tensor" (its version of a numpy array) instead of a numpy array
    x = torch.tensor(brain4.states, dtype=torch.float32)
    guess = brain4.net(x)
    print(guess.shape, "  should be torch.Size([5, 6])")
    print(guess)

    # count every weight and offset in the net
    print(sum(p.numel() for p in brain4.net.parameters()), "  should be 4998")