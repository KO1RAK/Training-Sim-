# Training Sim

Train walking, running, climbing and pushing in simulation, using the parts you
plan to buy, before you build the robot.

You list your motors and electronics, assign them to joints, and the sim builds a
robot with those weights, torques and speeds. It then learns by trial and error, and
reports which motors would overheat.

## Setup

```
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
sudo apt-get install libosmesa6      # only for videos on Linux without a GPU
```

## The dashboard

```
python -m trainsim dashboard
```

Open the link it prints. In a Codespace, use the "Open in Browser" pop-up or the
Ports tab.

- **Design:** change body, joints, motors and gearing, see the robot in 3D and which
  motors are too weak. Save, upload and download designs.
- **Parts:** add your own motors, batteries and boards.
- **Train:** teach a skill, watch it live, test it and measure the motors.
- **Courses:** place obstacles and points to reach, then send a robot that can walk
  round them. A planner picks a route with room for the robot; the learned skill does
  the walking. The robot is told where the obstacles are, it doesn't see them.

Training carries on if you close the dashboard. Only one job runs at a time.
The dashboard has no password, so keep its port private (the Codespaces default).

## Or use commands

```
python -m trainsim parts                       # what's in the parts list
python -m trainsim check quadruped             # weight, balance, motor strength
python -m trainsim train quadruped walk        # learn to walk
python -m trainsim play  quadruped walk        # test it, motor report, video
```

`play` saves its video as `runs/<robot>_<skill>/video.mp4`.

Skills: `stand`, `walk`, `run`, `climb` (stairs), `push` (a box to a target).
Teach walking first, then build on it:

```
python -m trainsim train quadruped run   --from walk
python -m trainsim train quadruped climb --from walk
python -m trainsim train quadruped push  --from walk
```

`--steps` sets how long to train (default 3,000,000). Ctrl-C stops early and saves.

## Your own robot

You can do all of this in the dashboard, or by editing files:

1. Add your motors to [parts/motors.yaml](parts/motors.yaml) and batteries, boards
   and sensors to [parts/electronics.yaml](parts/electronics.yaml). The values already
   there are approximate: **check them against the datasheets**.
2. Copy the closest file in [robots/](robots/) to `robots/my_robot.yaml`. Set the
   lengths and weights, and put a motor name on each joint. The comments in
   [quadruped.yaml](robots/quadruped.yaml) explain every field.
3. Run `python -m trainsim check my_robot` and fix anything marked `TOO WEAK`.
4. Train. If you change motors, weights or lengths later, train again.

Included bodies: `quadruped`, `mini_quadruped` (hobby servos), `biped`, `humanoid`.

## What it doesn't do yet

- **Gripping.** Robots can push objects, but hands are plain balls with no fingers.
- **Ladders and walls.** Climbing means stairs.
- **Bending, breaking and battery drain.** Frames are rigid and power is unlimited.
- **Collisions within one limb,** or between the torso and limbs, are ignored.
- **Running on the real robot.** A policy needs an IMU, joint angle and speed
  readings, and for `climb` and `push` also something that sees the ground or object.
  Plain hobby servos don't report their angle.

Floor grip, weights, motor strength and sensor noise are varied during training so a
skill is less likely to fail on real hardware. It can still fail: hold the robot on a
stand or tether for the first tests.
