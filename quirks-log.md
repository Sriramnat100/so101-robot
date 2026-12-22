# Quirks log

Every interesting quirk or problem hit while building the SO-101, kept as raw material
for finding real robotics problems (startup ideas). Newest at the bottom.

Each entry: what happened, the numbers if we measured them, and why it matters.

---

## Hardware and setup

### 1. Calibration writes limits into the servos (Nov 18)
- **Seen:** the first calibration skipped moving shoulder_pan. LeRobot saved that tiny range *into the servo itself* as its min/max limit, so the joint was stuck in a narrow range until we recalibrated.
- **Why it matters:** a setup tool quietly changed the hardware, and nothing warned about it.

### 2. Holding the arm while torque is on overloads a servo (Nov 19)
- **Seen:** wrist_flex threw "Overload error" twice. A hands-off test showed the servo was fine; the cause was a hand pushing the arm while the motors were holding position.
- **Why it matters:** people and powered robots sharing space is a problem from day one.

### 3. The iPhone camera only works at 1280×720 (Nov 23)
- **Seen:** 640×480 gave the wrong frame size and failed. Camera numbers also swap when the phone reconnects. Camera commands only work from your own terminal, because of macOS camera permissions.
- **Why it matters:** "just plug in a camera" hides a lot of friction.

### 4. Recording froze after every demo (Nov 27)
- **Seen:** saving video after each demo froze things for several seconds, so it looked broken. Fixed with `--dataset.streaming_encoding=true`.
- **Why it matters:** collecting data is the bottleneck, and the tools fight you.

---

## Training

### 5. Free Colab dies when your laptop does (Nov 28)
- **Seen:** a run died at step 6,692 when the laptop shut off. Nothing had been saved, because checkpoints were every 10,000 steps.
- **Why it matters:** training infrastructure for hobbyists and small teams is painful.

### 6. A policy trained on a GPU looks for that GPU (Nov 28)
- **Seen:** trained on Colab ("cuda"), run on the Mac ("mps"). It had to be told `--device=mps` or it failed.
- **Why it matters:** moving a model from where it was trained to where it runs is its own problem.

### 7. ACT memorized more than it learned (Nov 29)
- **Seen:** 3–4° off on demos it trained on, but 14° off on a new demo. More training steps (10k → 30k) didn't help on the new one.
- **Why it matters:** 50 demos is small, and the gap between "seen it" and "never seen it" is huge.

---

## Robot brains (my own nets)

### 8. A great quiz score can hide a useless brain (Nov 28 – Dec 3)
- **Seen:** the Statue (never moves) scored a 3.8° quiz miss and 0 vans. The Level 4 net scored a 2.4° quiz miss (the best yet) and still 0 vans.
- **Why:** guessing one step ahead while watching the real arm is easy. Driving alone, small mistakes snowball into poses the brain never saw.
- **Why it matters:** the number you train on isn't the thing you care about.

### 9. The lookup brain froze at the start line (Dec 2)
- **Seen:** the start pose looked exactly like the "parked" rows at the end of each recording, so the lookup said "you're done, stay put." Adding time as an input fixed it.
- **Why it matters:** the same robot pose can mean "about to start" or "just finished." Context matters.

### 10. A blind brain reaches for the average (Dec 20)
- **Seen:** with no van position, demos at different van spots look identical, so the net reaches for the middle of all 5 spots. Adding the van's x, y: grabs that landed on the van went from 0 to 2.
- **Why it matters:** an input's job is to break ties between situations that look the same otherwise.

### 11. Rare but critical moments get ignored (Dec 20)
- **Seen:** the gripper's next value is about the same as its current one on 72% of rows. Only ~10 rows per demo (2%) are "start opening now." The net learned "stay the same" and never let go of the van. Dropping the gripper from the score barely changes it (2.48° → 2.39°), so the average hides the problem.
- **Fixes to try:** a weighted loss (rare rows count more), or copying the rare rows.
- **Why it matters:** in robotics, the moments that matter most (grab, release, contact) are rare in the data.

### 12. Split train and test by whole demos, not by frames (Dec 20)
- **Seen:** frames 1/30 s apart are nearly identical. Split by random frames, and every test frame has a near-twin in training, so the score looks better than it is.
- **Why it matters:** an easy way to fool yourself.

### 13. Angles → position is easy, position → angles is hard (Dec 20)
- **Seen:** forward kinematics (joint angles → where the gripper is) always gives exactly one answer. Inverse kinematics (where you want the gripper → joint angles) can have several answers or none.
- **Also:** our data naturally has joint angles, but a real camera gives x, y. Say up front which world an idea assumes, our data or a real camera.
- **Why it matters:** the "easy" version in our data isn't the real-world version.

### 14. Should information be a net input or a hand-written rule? (Dec 20)
- **Rule of thumb:**
  - You know the exact rule and it's always true → plain code (a formula, a lookup).
  - You can't write the rule down, but you have examples → the neural net.
  - You know part of it → compute that part in code and feed it to the net.
- **Example:** gripper timing could be a net input ("here's the grab pose") or a rule ("within a few degrees of the grab pose → close").
- **Why it matters:** real robots mix both. Picking which is which is a design decision, not a given.

### 15. One training run can be luck (Dec 21)
- **Seen:** every training run starts from random knobs. Bonus 3 got 1/5 vans; it's worth rerunning before trusting it.
- **Why it matters:** one good demo video can be a lucky run.

### 16. Fixing one rare moment can expose another (Dec 21)
- **Seen:** Bonus 3.5 weighted the gripper's open/close rows ×20. It worked for the gripper: the miss on those rows went from 16 to about 5. But the arm froze at the start line in most spots.
- **First guess (wrong):** "you sit still ~2 s at the start of every demo, so 'stay put' wins." Bonus 3.6 cut those still frames out, and the freeze didn't go away (froze in 0, 1 and 2 of 5 spots over 3 random starts).
- **What's actually going on:** it's mostly luck. Plain Bonus 3 froze in 4/5 spots on one random start and 0/5 on two others. See #18.
- **Why it matters:** a story that sounds right ("it learned to sit still") can be wrong. Test the fix before believing the story.

### 18. One run per brain is not a real score (Dec 21)
- **Seen:** the same Bonus 3 code, trained 3 times with different random starting knobs, froze at the start in 4/5, 0/5 and 0/5 spots, and got 1/5 vans once (the official run) and 0/5 other times. The judge only trains once, so a single score is partly a coin flip.
- **Fix to try:** train each brain several times and report the average and the spread.
- **Why it matters:** with tiny test sets (5 spots) and random training, "it got 1 van" vs "0 vans" can be pure noise. Real robotics teams run many trials before claiming a win.

### 17. A dumb replay ties the neural net (Dec 21)
- **Seen:** Parrot (Level 1) ignores everything. It just plays back the first training demo frame by frame, by time. It still scored 1/5, the same as Bonus 3, the best neural net so far.
- **Why it matters:** when the object is always in about the same spot, plain replay is a strong baseline. Many real factory robots work exactly like this ("teach and repeat"). Learning only pays off when things move around.
