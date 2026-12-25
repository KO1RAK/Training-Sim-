import copy

import numpy as np
import pytest
import yaml

from trainsim.check import standing_loads
from trainsim.env import TASKS, RobotEnv
from trainsim.robot import ROOT, RobotError, build_robot, load_parts, load_robot

ROBOTS = sorted(p.stem for p in (ROOT / "robots").glob("*.yaml"))
MOTORS, ELECTRONICS = load_parts()
QUAD = yaml.safe_load((ROOT / "robots" / "quadruped.yaml").read_text())


def quad(change=None):
    cfg = copy.deepcopy(QUAD)
    if change:
        for limb in cfg["limbs"].values():
            change(limb["joints"][2])  # knee
    return build_robot("q", cfg, MOTORS, ELECTRONICS)


@pytest.mark.parametrize("name", ROBOTS)
def test_mass_matches_parts_and_pose_is_clear(name):
    r = load_robot(name)
    assert r.model.body("torso").subtreemass[0] == pytest.approx(r.mass)
    env = RobotEnv(r, "stand", randomize=False)
    env.reset(seed=0)
    env.data.qpos[2] += 0.1  # in the air, so any contact is the robot hitting itself
    import mujoco
    mujoco.mj_forward(env.model, env.data)
    assert env.data.ncon == 0


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("name", ROBOTS)
def test_runs_random_actions(name, task):
    env = RobotEnv(name, task, seconds=2)
    obs, _ = env.reset(seed=1)
    rng = np.random.default_rng(1)
    for _ in range(150):
        assert env.observation_space.contains(obs)
        obs, reward, term, trunc, _ = env.step(rng.uniform(-1, 1, env.n))
        assert np.isfinite(reward)
        if term or trunc:
            obs, _ = env.reset()


def test_motor_choice_changes_joint_and_weight():
    base, swapped = quad(), quad(lambda j: j.update(motor="cubemars_ak80_9"))
    knee = next(j for j in swapped.joints if j.name == "left_front_leg_knee")
    assert knee.peak == MOTORS["cubemars_ak80_9"]["peak_torque"]
    diff = 4 * (MOTORS["cubemars_ak80_9"]["mass"] - MOTORS["unitree_go_m8010_6"]["mass"])
    assert swapped.mass - base.mass == pytest.approx(diff)


def test_gear_and_count():
    knee = next(j for j in quad(lambda j: j.update(gear=2, count=2)).joints if j.name.endswith("knee"))
    spec = MOTORS["unitree_go_m8010_6"]
    assert knee.peak == pytest.approx(4 * spec["peak_torque"])
    assert knee.max_speed == pytest.approx(spec["max_speed"] / 2)


def test_motors_never_exceed_their_torque_speed_limit():
    env = RobotEnv("mini_quadruped", "walk", randomize=False)
    env.reset(seed=0)
    for i in range(100):
        env.step(np.full(env.n, 1.0 if i // 5 % 2 else -1.0))
        assert (np.abs(env.data.actuator_force) <= env.peak + 1e-9).all()
        if env.data.qpos[2] < 0.05:
            env.reset()


def test_standing_loads_are_mirror_symmetric_and_carry_the_weight():
    r = quad()
    torque, balanced = standing_loads(r)
    assert balanced
    t = dict(zip([j.name for j in r.joints], torque))
    for name, value in t.items():
        if name.startswith("left_"):
            assert value == pytest.approx(t[name.replace("left_", "right_")], abs=1e-6)
    assert t["left_front_leg_knee"] > 1


def test_stairs_geometry_matches_ground_function():
    import mujoco
    env = RobotEnv("quadruped", "climb", randomize=False, difficulty=0.5)
    env.reset(seed=0)
    for x in np.linspace(1.0, 4.0, 13):
        if np.min(np.abs(env.steps_x - x)) < 1e-3:
            continue
        hit = np.zeros(1, np.int32)
        dist = mujoco.mj_ray(env.model, env.data, np.array([x, 2.0, 5.0]), np.array([0, 0, -1.0]),
                             None, 1, -1, hit, None)
        assert 5 - dist == pytest.approx(float(env.ground(x)), abs=1e-6)


@pytest.mark.parametrize("change, message", [
    (lambda j: j.update(motor="unitree_go_m8010"), "Did you mean 'unitree_go_m8010_6'"),
    (lambda j: j.pop("motor", None), "missing 'motor'"),
    (lambda j: j.update(axis="sideways"), "not one of"),
    (lambda j: j.update(stand=10), "outside its range"),
])
def test_mistakes_get_readable_errors(change, message):
    with pytest.raises(RobotError, match=message):
        quad(change)


def test_parallel_robots_match_a_single_one():
    from trainsim.vec import RobotVecEnv
    venv = RobotVecEnv("mini_quadruped", "walk", num_envs=4, seed=0, workers=2)
    try:
        obs = venv.reset()
        singles = [RobotEnv("mini_quadruped", "walk") for _ in range(4)]
        for i, e in enumerate(singles):
            assert np.allclose(obs[i], e.reset(seed=i)[0])
        actions = np.random.default_rng(0).uniform(-1, 1, (4, venv.action_space.shape[0]))
        obs, rewards, _, _ = venv.step(actions)
        for i, e in enumerate(singles):
            o, r, *_ = e.step(actions[i])
            assert np.allclose(obs[i], o) and rewards[i] == pytest.approx(r, abs=1e-5)
    finally:
        venv.close()


WALL = dict(obstacles=[dict(type="box", at=[2, 0], size=[0.3, 1.6, 0.5], turn=0)], points=[[4, 0]])


def test_route_goes_round_obstacles():
    from trainsim.course import Planner, clean
    c = clean(WALL)
    planner = Planner(c, 0.3)
    route = [[0, 0], *planner.route([0, 0], [4, 0])]
    assert len(route) > 2 and route[-1] == [4, 0]
    for a, b in zip(route, route[1:]):
        assert planner.room(np.linspace(a, b, 100)).min() > 0.25


def test_impossible_courses_are_explained():
    from trainsim.course import CourseError, Navigator, clean
    box = lambda x, y, l, w: dict(type="box", at=[x, y], size=[l, w, 1])
    cage = [box(3, 1, 2.2, .1), box(3, -1, 2.2, .1), box(2, 0, .1, 2), box(4, 0, .1, 2)]
    with pytest.raises(CourseError, match="no gap wide enough"):
        Navigator(clean(dict(obstacles=cage, points=[[3, 0]])), 0.3, 0.2)
    with pytest.raises(CourseError, match="too close"):
        Navigator(clean(dict(WALL, points=[[2, 0]])), 0.3, 0.2)
    with pytest.raises(CourseError, match="at least one point"):
        Navigator(clean(dict(points=[])), 0.3, 0.2)


def test_course_obstacles_are_solid_and_heading_points_at_route():
    from trainsim.course import clean
    c = clean(WALL)
    env = RobotEnv(load_robot("quadruped", obstacles=c["obstacles"]), "walk", randomize=False, course=c)
    env.reset(seed=0)
    assert 0.2 < abs(env.heading_goal) < 1.5
    env.data.qpos[0] = 2.0
    env.step(np.zeros(env.n))
    assert env.bumps == 1
