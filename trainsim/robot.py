"""Turn a robot file plus the parts lists into a MuJoCo model."""
import difflib
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
AXES = {"roll": (1, 0, 0), "pitch": (0, 1, 0), "yaw": (0, 0, 1)}
DIRECTIONS = {"down": (0, 0, -1), "up": (0, 0, 1), "out": (0, 1, 0), "forward": (1, 0, 0)}
MAX_STEPS = 6  # stairs in the climbing course

# Collision groups. World touches everything; limbs touch other limbs.
WORLD, LIMB = 1, 2


class RobotError(ValueError):
    """A mistake in a robot or parts file, worded for the person who wrote it."""


@dataclass
class Joint:
    name: str
    motor: str
    peak: float        # Nm at the joint, after count and gear
    continuous: float  # Nm
    max_speed: float   # rad/s
    kp: float
    kd: float
    stand: float       # rad
    axis: str
    is_leg: bool


@dataclass
class Robot:
    name: str
    xml: str
    model: mujoco.MjModel
    joints: list
    feet: list         # geom names
    foot_phase: np.ndarray
    stand_height: float  # torso centre above the ground
    leg_length: float
    mass: float


def load_parts(root=ROOT):
    """The supplied parts lists, plus (and overridden by) parts added in the dashboard."""
    def read(name):
        merged = {}
        for f in (f"{name}.yaml", f"my_{name}.yaml"):
            path = root / "parts" / f
            if path.exists():
                merged.update(yaml.safe_load(path.read_text()) or {})
        return merged
    return read("motors"), read("electronics")


def _need(d, key, where):
    if not isinstance(d, dict) or key not in d:
        raise RobotError(f"{where}: missing '{key}'")
    return d[key]


def _positive(d, key, where):
    v = _need(d, key, where)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
        raise RobotError(f"{where}: '{key}' must be a number above 0, got {v!r}")
    return float(v)


def _lookup(table, key, kind, where):
    if key not in table:
        close = difflib.get_close_matches(str(key), table, 1)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        raise RobotError(f"{where}: no {kind} called '{key}' in the parts list.{hint}")
    return table[key]


def _choice(table, key, where):
    if key not in table:
        raise RobotError(f"{where}: '{key}' is not one of {', '.join(table)}")
    return table[key]


def _v(values):
    return " ".join(f"{float(x):.6g}" for x in values)


def load_source(name, root=ROOT):
    """Everything a robot is built from: its design and the parts it uses."""
    path = Path(name)
    if path.suffix not in (".yaml", ".yml"):
        path = root / "robots" / f"{name}.yaml"
    if not path.exists():
        have = ", ".join(sorted(p.stem for p in (root / "robots").glob("*.yaml")))
        raise RobotError(f"No robot file at {path}. Available: {have}")
    cfg = yaml.safe_load(path.read_text())
    motors, electronics = load_parts(root)
    text = str(cfg)
    used = lambda table: {k: v for k, v in table.items() if repr(k) in text}
    return dict(name=path.stem, cfg=cfg, motors=used(motors), electronics=used(electronics))


def load_robot(name, root=ROOT, obstacles=()):
    source = load_source(name, root)
    # Use the full parts lists here so a misspelt name can get a suggestion.
    return build_robot(source["name"], source["cfg"], *load_parts(root), obstacles)


def build_robot(name, cfg, motors, electronics, obstacles=()):
    root = ET.Element("mujoco", model=name)
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep="0.004", integrator="implicitfast",
                  iterations="10", ls_iterations="10")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")
    ET.SubElement(visual, "headlight", ambient="0.35 0.35 0.35", diffuse="0.5 0.5 0.5")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="sky", type="skybox", builtin="gradient",
                  rgb1="0.75 0.85 0.95", rgb2="0.95 0.97 1", width="64", height="64")
    ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker",
                  rgb1="0.42 0.47 0.52", rgb2="0.50 0.55 0.60", width="256", height="256")
    ET.SubElement(asset, "material", name="grid", texture="grid", texrepeat="2 2", texuniform="true")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 6", dir="0.2 0.2 -1", directional="true", diffuse="0.6 0.6 0.6")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 1", material="grid",
                  contype=str(WORLD), conaffinity="0", friction="0.9 0.01 0.001")
    # Course pieces sit far below the floor until a task moves them into place.
    for i in range(MAX_STEPS):
        b = ET.SubElement(world, "body", name=f"step{i}", mocap="true", pos="0 0 -20")
        ET.SubElement(b, "geom", name=f"step{i}", type="box", size="1 4 1", contype=str(WORLD),
                      conaffinity="0", friction="0.9 0.01 0.001", rgba=f"0.55 {0.5 - 0.03 * i} 0.35 1")
    ET.SubElement(world, "site", name="goal", type="cylinder", size="0.15 0.002", pos="0 0 -20",
                  rgba="0.2 0.8 0.3 0.6")

    for i, o in enumerate(obstacles):
        height = o["size"][-1]
        shape = dict(type="box", size=_v(np.array(o["size"]) / 2)) if o["type"] == "box" else \
            dict(type="cylinder", size=_v((o["size"][0] / 2, height / 2)))
        ET.SubElement(world, "geom", name=f"obstacle{i}", pos=_v((*o["at"], height / 2)),
                      euler=_v((0, 0, math.radians(o.get("turn", 0)))), contype=str(WORLD),
                      conaffinity="0", rgba="0.72 0.45 0.25 1", **shape)

    contact = ET.SubElement(root, "contact")
    actuator = ET.SubElement(root, "actuator")

    tcfg = _need(cfg, "torso", name)
    size = _need(tcfg, "size", "torso")
    torso = ET.SubElement(world, "body", name="torso", pos="0 0 1")
    ET.SubElement(torso, "freejoint", name="root")
    ET.SubElement(torso, "site", name="imu")
    ET.SubElement(torso, "geom", name="torso", type="box", size=_v(np.array(size) / 2),
                  mass=str(_positive(tcfg, "mass", "torso")), contype="0", conaffinity=str(WORLD),
                  rgba="0.20 0.35 0.60 1")
    for i, item in enumerate(tcfg.get("parts") or []):
        where = f"torso part {i + 1}"
        key = _need(item, "part", where)
        part = _lookup(electronics, key, "electronics part", where)
        ET.SubElement(torso, "geom", type="box", pos=_v(item.get("at", (0, 0, 0))),
                      size=_v(np.array(part.get("size", (0.05, 0.05, 0.02))) / 2),
                      mass=str(_positive(part, "mass", key)), contype="0", conaffinity="0",
                      rgba="0.85 0.65 0.15 1")

    joints, feet, phases, leg_lengths = [], [], [], []
    for limb, lcfg in _need(cfg, "limbs", name).items():
        sides = [("left_", 1), ("right_", -1)] if lcfg.get("mirror") else [("", 1)]
        end = _need(lcfg, "end", limb)
        end_type = _need(end, "type", f"{limb} end")
        _choice({"ball_foot": 1, "flat_foot": 1, "hand": 1}, end_type, f"{limb} end type")
        is_leg = end_type != "hand"
        for side_i, (prefix, side) in enumerate(sides):
            parent, pos = torso, np.array(_need(lcfg, "attach", limb), float) * (1, side, 1)
            chain = []
            for jcfg in _need(lcfg, "joints", limb):
                jname = f"{prefix}{limb}_{_need(jcfg, 'name', limb)}"
                key = _need(jcfg, "motor", jname)
                spec = _lookup(motors, key, "motor", jname)
                axis = _need(jcfg, "axis", jname)
                vec = _choice(AXES, axis, f"{jname} axis")
                count, gear = int(jcfg.get("count", 1)), float(jcfg.get("gear", 1))
                if count < 1 or gear <= 0:
                    raise RobotError(f"{jname}: count must be at least 1 and gear above 0")
                peak = _positive(spec, "peak_torque", key) * count * gear
                cont = _positive(spec, "continuous_torque", key) * count * gear
                speed = _positive(spec, "max_speed", key) / gear
                lo, hi = np.radians(_need(jcfg, "range", jname))
                stand = math.radians(jcfg.get("stand", 0))
                if not lo <= stand <= hi:
                    raise RobotError(f"{jname}: stand angle is outside its range")
                if side < 0 and axis != "pitch":  # mirror image
                    lo, hi, stand = -hi, -lo, -stand

                # The motor's weight sits at the joint, on the piece before it.
                dia, thick = spec.get("size", (0.04, 0.04))
                ET.SubElement(parent, "geom", name=f"motor_{jname}", type="cylinder", size=_v((dia / 2, thick / 2)),
                              pos=_v(pos), zaxis=_v(vec), contype="0", conaffinity="0",
                              mass=str(_positive(spec, "mass", key) * count), rgba="0.15 0.15 0.17 1")
                body = ET.SubElement(parent, "body", name=jname, pos=_v(pos))
                kp = float(jcfg.get("stiffness", peak / 0.5))
                kd = float(jcfg.get("damping", kp * 0.03))
                inertia = float(spec.get("rotor_inertia", 4e-4 * spec["peak_torque"])) * count * gear**2
                ET.SubElement(body, "joint", name=jname, axis=_v(vec), range=_v((lo, hi)),
                              limited="true", armature=f"{inertia:.6g}",
                              frictionloss=f"{0.01 * peak:.6g}")
                link = _need(jcfg, "link", jname)
                length = _positive(link, "length", f"{jname} link")
                d = np.array(_choice(DIRECTIONS, link.get("direction", "down"), f"{jname} direction"), float)
                tip = d * (1, side, 1) * length
                ET.SubElement(body, "geom", type="capsule", fromto=_v((0, 0, 0, *tip)),
                              size=str(link.get("radius", 0.015)), contype=str(LIMB),
                              conaffinity=str(WORLD | LIMB), mass=str(_positive(link, "mass", f"{jname} link")),
                              rgba="0.75 0.77 0.80 1")
                ET.SubElement(actuator, "general", name=jname, joint=jname, biastype="affine",
                              gainprm=f"{kp:.6g}", biasprm=f"0 {-kp:.6g} {-kd:.6g}",
                              forcelimited="true", forcerange=_v((-peak, peak)))
                joints.append(Joint(jname, key, peak, cont, speed, kp, kd, stand, axis, is_leg))
                chain.append(jname)
                parent, pos = body, tip
            # Neighbouring pieces overlap at the joints, so a limb never hits itself.
            for i, a in enumerate(chain):
                for b in chain[i + 1:]:
                    ET.SubElement(contact, "exclude", body1=a, body2=b)

            tip_name = f"{prefix}{limb}_end"
            shape = dict(name=tip_name, mass=str(_positive(end, "mass", f"{limb} end")),
                         contype=str(LIMB), conaffinity=str(WORLD | LIMB),
                         friction="1.0 0.01 0.001", rgba="0.1 0.1 0.1 1")
            if end_type == "flat_foot":
                pos = pos + (end.get("forward", 0), 0, 0)
                shape.update(type="box", size=_v(np.array(_need(end, "size", f"{limb} end")) / 2))
            else:
                shape.update(type="sphere", size=str(_positive(end, "radius", f"{limb} end")))
            ET.SubElement(parent, "geom", pos=_v(pos), **shape)
            if is_leg:
                feet.append(tip_name)
                default = [0.0, 0.5] if len(sides) == 2 else [0.0]
                phases.append(lcfg.get("gait_phase", default)[side_i])
                leg_lengths.append(sum(j["link"]["length"] for j in lcfg["joints"]
                                       if j["link"].get("direction", "down") == "down"))
    if not feet:
        raise RobotError(f"{name}: needs at least one limb ending in ball_foot or flat_foot")

    robot_mass = _subtree_mass(torso)
    # Something to push, sized to the robot.
    leg = float(np.mean(leg_lengths))
    half = 0.35 * leg
    box = ET.SubElement(world, "body", name="box", pos="0 0 30", gravcomp="1")
    ET.SubElement(box, "freejoint", name="box")
    ET.SubElement(box, "geom", name="box", type="box", size=_v((half, half * 1.5, half)),
                  mass=f"{0.12 * robot_mass:.6g}", contype=str(WORLD), conaffinity=str(WORLD),
                  friction="0.4 0.01 0.001", rgba="0.80 0.35 0.20 1")

    ET.indent(root)
    xml = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml)

    # Drop the standing robot so its lowest foot just touches the ground.
    data = mujoco.MjData(model)
    data.qpos[7:7 + len(joints)] = [j.stand for j in joints]
    mujoco.mj_forward(model, data)
    lowest = min(_bottom(model, data, model.geom(f).id) for f in feet)
    height = float(data.body("torso").xpos[2] - lowest)
    return Robot(name, xml, model, joints, feet, np.array(phases, float), height, leg, robot_mass)


def _subtree_mass(body):
    return sum(float(g.get("mass")) for g in body.iter("geom"))


def _bottom(model, data, gid):
    """Height of a geom's lowest point."""
    z, size = data.geom_xpos[gid][2], model.geom_size[gid]
    if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_SPHERE:
        return z - size[0]
    return z - np.abs(data.geom_xmat[gid].reshape(3, 3)[2]) @ size
