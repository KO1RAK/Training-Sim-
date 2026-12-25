"""Is a design balanced, and are its motors strong enough?"""
import mujoco
import numpy as np


def verdict(load):
    return "OK" if load < 0.7 else "TIGHT" if load <= 1.0 else "TOO WEAK"


def standing_loads(robot):
    """Torque each joint needs to hold the standing pose, by balancing forces.

    Returns (torques, balanced): balanced is False if the centre of mass is not
    above the feet, so the robot would tip over without moving.
    """
    m = robot.model
    d = mujoco.MjData(m)
    n = len(robot.joints)
    d.qpos[2] = robot.stand_height
    d.qpos[7:7 + n] = [j.stand for j in robot.joints]
    mujoco.mj_forward(m, d)
    com = d.subtree_com[m.body("torso").id][:2]
    points = []  # (body, place on the ground)
    for f in robot.feet:
        g = m.geom(f)
        corners = [(0, 0)]
        if g.type[0] == mujoco.mjtGeom.mjGEOM_BOX:
            corners = [(sx * g.size[0], sy * g.size[1]) for sx in (-1, 1) for sy in (-1, 1)]
        points += [(g.bodyid[0], d.geom(f).xpos + d.geom(f).xmat.reshape(3, 3) @ (*c, 0)) for c in corners]
    xy = np.array([p[:2] for _, p in points])
    # Share the weight between contact points so nothing tips.
    A = np.vstack([np.ones(len(xy)), (xy - com).T])
    force = np.linalg.lstsq(A, np.array([robot.mass * 9.81, 0, 0]), rcond=None)[0]
    balanced = bool(np.all(com >= xy.min(0) - 1e-6) and np.all(com <= xy.max(0) + 1e-6))
    torque = d.qfrc_bias[6:6 + n].copy()
    for (body, p), f in zip(points, force):
        jac = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jac, None, p, body)
        torque -= jac[2, 6:6 + n] * f
    return np.abs(torque), balanced


def check(robot):
    torque, balanced = standing_loads(robot)
    joints = []
    for j, t in zip(robot.joints, torque):
        # A leg carries about double while others lift, then rests: x1.5 on average.
        load = float(t * (1.5 if j.is_leg else 1) / j.continuous)
        joints.append(dict(joint=j.name, motor=j.motor, torque=float(t), continuous=j.continuous,
                           load=load, verdict=verdict(load)))
    return dict(name=robot.name, mass=robot.mass, height=robot.stand_height, leg=robot.leg_length,
                balanced=balanced, joints=joints)
