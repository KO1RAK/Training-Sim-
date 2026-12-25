"""The training world: one robot, one task, one episode at a time."""
import gymnasium as gym
import mujoco
import numpy as np

from .course import Navigator
from .robot import MAX_STEPS, load_robot

TASKS = ("stand", "walk", "run", "climb", "push")
SUBSTEPS = 5          # physics steps per decision: 4 ms x 5 = 50 decisions a second
SCAN = np.linspace(-0.5, 2.0, 9)  # where the ground is sampled, in leg lengths ahead
ACTION_RANGE = {"roll": 0.25, "pitch": 0.6, "yaw": 0.25}  # rad either side of standing


class RobotEnv(gym.Env):
    """Observation, the same layout for every task so skills can be carried over:
    tilt(3) turn rate(3) joint angle/speed/last action(3n) command(2)
    step clock(2) ground scan(9) object and goal position(4)
    """
    metadata = {"render_modes": []}

    def __init__(self, robot, task="walk", randomize=True, seconds=10.0, difficulty=None, course=None):
        if task not in TASKS:
            raise ValueError(f"task must be one of {', '.join(TASKS)}")
        self.robot = load_robot(robot) if isinstance(robot, str) else robot
        self.task, self.randomize = task, randomize
        self.max_steps = int(seconds * 50)
        self.model = m = self.robot.model
        self.data = mujoco.MjData(m)
        js = self.robot.joints
        self.n = n = len(js)
        self.stand = np.array([j.stand for j in js])
        self.peak = np.array([j.peak for j in js])
        self.continuous = np.array([j.continuous for j in js])
        self.max_speed = np.array([j.max_speed for j in js])
        self.scale = np.array([ACTION_RANGE[j.axis] for j in js])
        self.lo, self.hi = m.jnt_range[1:1 + n].T.copy()
        self.torso = m.body("torso").id
        self.feet = np.array([m.geom(f).id for f in self.robot.feet])
        self.box = m.body("box").id
        self.box_half = float(m.geom("box").size[2])
        self.step_mocap = np.array([m.body(f"step{i}").mocapid[0] for i in range(MAX_STEPS)])
        self.goal_site = m.site("goal").id
        self.base_mass, self.base_inertia = m.body_mass.copy(), m.body_inertia.copy()
        self.base_friction = m.geom_friction.copy()
        leg = self.leg = self.robot.leg_length
        # Speeds that look like the same gait at any size (constant Froude number).
        natural = np.sqrt(9.81 * leg)
        self.walk_speed, self.run_speed = 0.3 * natural, 0.8 * natural
        self.period = 2.6 * np.sqrt(leg / 9.81) * (0.8 if task == "run" else 1.0) + 0.1
        self.fixed_level = difficulty is not None
        self.level = 0.15 if difficulty is None else float(difficulty)
        self.action_space = gym.spaces.Box(-1, 1, (n,), np.float32)
        self.observation_space = gym.spaces.Box(-10, 10, (8 + 3 * n + 2 + len(SCAN) + 4,), np.float32)
        self.steps_x = None
        # On a course, a route planner gives the directions. The robot itself must have
        # been built with the course's obstacles in place.
        self.course = course and Navigator(course, self._radius(), max(0.15, 0.6 * leg))
        self.obstacles = [i for i in range(m.ngeom) if m.geom(i).name.startswith("obstacle")]

    def _radius(self):
        """Clearance the robot needs, from its middle, with a little to spare."""
        d = mujoco.MjData(self.model)
        d.qpos[2], d.qpos[7:7 + self.n] = 1, self.stand
        mujoco.mj_forward(self.model, d)
        geoms = [i for i in range(self.model.ngeom)
                 if self.model.body_rootid[self.model.geom_bodyid[i]] == self.torso]
        return 1.15 * max(float(np.hypot(*d.geom_xpos[i][:2])) + self.model.geom_size[i][0] * (i != geoms[0])
                          for i in geoms)

    # ---------------------------------------------------------------- setup
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng, m, d = self.np_random, self.model, self.data
        mujoco.mj_resetData(m, d)
        self.t, self.last_action = 0, np.zeros(self.n)
        self.phase = rng.random()
        self.heading_goal = 0.0
        self.torque_sq, self.torque_peak = np.zeros(self.n), np.zeros(self.n)
        self.at_limit = np.zeros(self.n)
        self._randomize()

        d.qpos[7:7 + self.n] = np.clip(self.stand + rng.uniform(-0.05, 0.05, self.n), self.lo, self.hi)
        d.qpos[2] = self.robot.stand_height + 0.01 * self.leg
        d.qpos[3:7] = (1, 0, 0, 0)

        self._place_stairs()
        self._place_box()
        self._pick_command()
        if self.course:
            self.course.reset()
            self.bumps, self.touching = 0, False
            self.heading_goal = self.course.steer(d.qpos[:2])
        mujoco.mj_forward(m, d)
        if self.task == "push":
            self.prev_goal_dist = self._box_goal_dist()
        return self._obs(), {}

    def _randomize(self):
        """Vary what you can't measure exactly, so the policy survives real life."""
        rng, m = self.np_random, self.model
        self.strength = np.ones(self.n)
        self.next_shove = 10**9
        if not self.randomize:
            return
        m.geom_friction[:, 0] = self.base_friction[:, 0] * rng.uniform(0.6, 1.2)
        mass = rng.uniform(0.9, 1.1, m.nbody)
        m.body_mass[:] = self.base_mass * mass
        m.body_inertia[:] = self.base_inertia * mass[:, None]
        self.strength = rng.uniform(0.85, 1.05, self.n)
        self.next_shove = rng.integers(100, 250)

    def _place_stairs(self):
        self.steps_x = None
        if self.task != "climb":
            return
        self.step_height = self.level * 0.4 * self.leg
        depth = 1.2 * self.leg
        self.steps_x = 2.0 * self.leg + depth * np.arange(MAX_STEPS)
        for i, mid in enumerate(self.step_mocap):
            # Blocks are 2 m long and overlap; the last one forms the landing.
            self.data.mocap_pos[mid] = (self.steps_x[i] + 1, 0, (i + 1) * self.step_height - 1)

    def _place_box(self):
        if self.task != "push":
            return
        rng, a = self.np_random, 6 + self.n + 1
        self.model.body_gravcomp[self.box] = 0
        x = 2.5 * self.leg + self.robot.model.geom("torso").size[0]
        self.data.qpos[a:a + 3] = (x, rng.uniform(-0.3, 0.3) * self.leg, self.box_half)
        self.goal = np.array([x + 3 * self.leg, rng.uniform(-0.5, 0.5) * self.leg])
        self.model.site_pos[self.goal_site] = (*self.goal, 0.003)

    def _pick_command(self):
        rng = self.np_random
        self.speed = {
            "stand": 0.0,
            # Sometimes nearly still, so it learns to turn on the spot.
            "walk": rng.uniform(0.3, 1.2) * self.walk_speed if rng.random() < 0.75 else 0.0,
            "run": rng.uniform(0.7, 1.1) * self.run_speed,
        }.get(self.task, self.walk_speed)
        if self.task in ("walk", "run") and self.randomize:
            # Mostly gentle bends, with some sharp turns.
            self.heading_goal += rng.uniform(-0.5, 0.5) if rng.random() < 0.6 else rng.uniform(-np.pi, np.pi)

    # ------------------------------------------------------------ geometry
    def ground(self, x):
        """Ground height at x (the course is the same all the way across)."""
        x = np.asarray(x, float)
        if self.steps_x is None:
            return np.zeros_like(x)
        return self.step_height * np.searchsorted(self.steps_x, x, side="right")

    def _box_goal_dist(self):
        return float(np.linalg.norm(self.data.xpos[self.box][:2] - self.goal))

    def _yaw(self):
        r = self.data.xmat[self.torso]
        return np.arctan2(r[3], r[0])

    def _turn_command(self):
        target = self.heading_goal
        if self.task == "push":
            to_box = self.data.xpos[self.box][:2] - self.data.qpos[:2]
            target = np.arctan2(to_box[1], to_box[0])
        err = (target - self._yaw() + np.pi) % (2 * np.pi) - np.pi
        return float(np.clip(1.5 * err, -0.8, 0.8))

    def _obs(self):
        d, n, rng = self.data, self.n, self.np_random
        R = d.xmat[self.torso].reshape(3, 3)
        self.turn = self._turn_command()
        q = d.qpos[7:7 + n] - self.stand
        qd = d.qvel[6:6 + n]
        tilt, gyro = R[2].copy(), d.qvel[3:6].copy()
        if self.randomize:  # sensor noise
            q = q + rng.normal(0, 0.01, n)
            qd = qd + rng.normal(0, 0.02, n) * self.max_speed
            tilt += rng.normal(0, 0.02, 3)
            gyro += rng.normal(0, 0.1, 3)
        yaw = self._yaw()
        x = d.qpos[0]
        scan = np.zeros(len(SCAN))
        if self.steps_x is not None:
            scan = (self.ground(x + SCAN * self.leg * np.cos(yaw)) - self.ground(x)) / self.leg
        things = np.zeros(4)
        if self.task == "push":
            c, s = np.cos(yaw), np.sin(yaw)
            to_body = np.array([[c, s], [-s, c]])
            things[:2] = to_body @ (d.xpos[self.box][:2] - d.qpos[:2]) / (3 * self.leg)
            things[2:] = to_body @ (self.goal - d.qpos[:2]) / (3 * self.leg)
        ang = 2 * np.pi * self.phase
        clock = (0, 0) if self.task == "stand" else (np.sin(ang), np.cos(ang))
        obs = np.concatenate([tilt, gyro * 0.25, q, qd / self.max_speed, self.last_action,
                              (self.speed / self.run_speed, self.turn), clock, scan * 2, things])
        return np.clip(obs, -10, 10).astype(np.float32)

    # ---------------------------------------------------------------- step
    def step(self, action):
        m, d, n = self.model, self.data, self.n
        action = np.clip(np.asarray(action, float), -1, 1)
        d.ctrl[:] = np.clip(self.stand + action * self.scale, self.lo, self.hi)
        if self.t == self.next_shove:
            d.qvel[:2] += self.np_random.uniform(-0.2, 0.2, 2) * np.sqrt(9.81 * self.leg)
        power = 0.0
        x0, y0 = d.qpos[:2].copy()
        for _ in range(SUBSTEPS):
            # A motor gives full torque only when still, and none at top speed.
            ratio = d.qvel[6:6 + n] / self.max_speed
            limit = self.peak * self.strength
            m.actuator_forcerange[:, 1] = limit * np.clip(1 - ratio, 0, 1)
            m.actuator_forcerange[:, 0] = -limit * np.clip(1 + ratio, 0, 1)
            mujoco.mj_step(m, d)
            tau = d.actuator_force
            self.torque_sq += tau * tau
            power += np.abs(tau * d.qvel[6:6 + n]).sum()
        self.torque_peak = np.maximum(self.torque_peak, np.abs(tau))
        self.at_limit += np.abs(tau) > 0.98 * self.peak * self.strength * np.clip(1 - np.abs(ratio), 0.02, 1)
        self.t += 1
        self.phase = (self.phase + 0.02 / self.period) % 1

        R = d.xmat[self.torso].reshape(3, 3)
        yaw = self._yaw()
        vx, vy = (d.qpos[0] - x0) / 0.02, (d.qpos[1] - y0) / 0.02
        forward = vx * np.cos(yaw) + vy * np.sin(yaw)
        sideways = -vx * np.sin(yaw) + vy * np.cos(yaw)
        height = d.qpos[2] - self.ground(d.qpos[0])
        fallen = R[2, 2] < 0.5 or height < 0.45 * self.robot.stand_height or not np.isfinite(d.qpos).all()

        sigma = max(self.speed, 0.5 * self.walk_speed) * 0.5
        track = np.exp(-((forward - self.speed) ** 2 + sideways**2) / sigma**2)
        reward = {
            "alive": 0.5,
            "speed": 2.0 * track,
            "turn": 0.7 * np.exp(-((d.qvel[5] - self.turn) / 0.5) ** 2),
            "upright": -1.5 * (1 - R[2, 2]) - 0.02 * float(d.qvel[3:5] @ d.qvel[3:5]),
            "height": -2.0 * abs(height / self.robot.stand_height - 1),
            "smooth": -0.02 * float(((action - self.last_action) ** 2).sum()) * 12 / n,
            "effort": -0.3 * float(np.mean((d.actuator_force / self.continuous) ** 2).clip(0, 5)) * 0.2
                      - 0.02 * min(power / SUBSTEPS / (self.robot.mass * 9.81 * self.walk_speed), 10),
            "gait": 0.8 * self._gait(),
        }
        info, done = {}, False
        if self.task == "climb":
            top = self.steps_x[-1] + self.leg * 0.5
            info["success"] = done = bool(d.qpos[0] > top and not fallen)
            reward["climb"] = 1.0 * float(np.clip(vx / self.walk_speed, -1, 1.2))
        if self.task == "push":
            dist = self._box_goal_dist()
            reward["push"] = 40.0 * (self.prev_goal_dist - dist) / self.leg
            self.prev_goal_dist = dist
            info["success"] = done = bool(dist < 0.6 * self.leg and not fallen)
        total = 0.1 * sum(reward.values())
        if fallen:
            total -= 1.0
        if done:
            total += 5.0
        self.last_action = action

        if self.course and not fallen:
            heading = self.course.steer(d.qpos[:2])
            done = info["success"] = heading is None
            if not done:
                self.heading_goal = heading
                # Slow down to turn, and turn on the spot for sharp corners.
                off = abs((heading - yaw + np.pi) % (2 * np.pi) - np.pi)
                top = self.run_speed if self.task == "run" else self.walk_speed
                self.speed = top * float(np.clip(1.3 - 1.5 * off, 0.35 if self.task == "run" else 0.0, 1.0))
            geoms = d.contact.geom
            touch = len(geoms) > 0 and bool(np.isin(geoms, self.obstacles).any())
            self.bumps += touch and not self.touching
            self.touching = touch
        truncated = self.t >= self.max_steps
        if not self.course and self.t % 200 == 0 and self.task in ("walk", "run"):
            self._pick_command()
        if (fallen or done or truncated) and self.task == "climb" and not self.fixed_level:
            # Taller stairs after a success, lower after a failure.
            self.level = float(np.clip(self.level + (0.05 if done else -0.03), 0.1, 1.0))
        info.update(fallen=bool(fallen), forward_speed=forward, reward_terms=reward)
        return self._obs(), float(total), bool(fallen or done), truncated, info

    def _gait(self):
        """How well the feet follow the step clock: share of feet doing the right thing."""
        touching, heights = np.zeros(len(self.feet)), self.data.geom_xpos[self.feet]
        geoms = self.data.contact.geom
        for i, f in enumerate(self.feet):
            touching[i] = len(geoms) > 0 and (geoms == f).any()
        if self.task == "stand":
            return touching.mean()
        phase = (self.phase + self.robot.foot_phase) % 1
        swing = phase < (0.5 if self.task == "run" else 0.4)
        lift = heights[:, 2] - self.ground(heights[:, 0])
        clear = np.clip(lift / (0.15 * self.leg), 0, 1)
        return float(np.where(swing, (1 - touching) * (0.4 + 0.6 * clear), touching).mean())

    # -------------------------------------------------------------- report
    def motor_report(self):
        """Per joint: heating load, worst torque, and time spent flat out (all 0-1+)."""
        steps = max(self.t, 1)
        rms = np.sqrt(self.torque_sq / (steps * SUBSTEPS))
        return rms / self.continuous, self.torque_peak / self.peak, self.at_limit / steps
