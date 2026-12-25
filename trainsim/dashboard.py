"""The dashboard's web server: design robots, manage parts, train and watch."""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import mujoco
import numpy as np
import yaml

from .check import check
from .course import CourseError, clean
from .env import TASKS, RobotEnv
from .jobs import active, any_active, read_json, run_dir, write_atomic
from .robot import ROOT, RobotError, build_robot, load_parts, load_robot, load_source

WEB = Path(__file__).parent / "web"
ROBOTS = ROOT / "robots"
COURSES = ROOT / "courses"
EXAMPLES = {"quadruped", "mini_quadruped", "biped", "humanoid"}
PART_FIELDS = {"motors": ("mass", "peak_torque", "continuous_torque", "max_speed"), "electronics": ("mass",)}
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}
FPS = 25
lock = threading.Lock()   # one change at a time
children = []             # training processes we started


class Problem(Exception):
    """Something to tell the person, with an HTTP status."""
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def clean_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_]{0,40}", name):
        raise Problem("Names can use small letters, numbers and underscores, and start with a letter or number.")
    return name


def known_task(task):
    if task not in TASKS:
        raise Problem(f"Unknown skill '{task}'", 404)
    return task


def build(name, cfg, motors=None, electronics=None, obstacles=()):
    """Build a design that may be half finished or hand written."""
    if motors is None:
        motors, electronics = load_parts()
    try:
        return build_robot(name, cfg, motors, electronics, obstacles)
    except RobotError as e:
        raise Problem(str(e))
    except (ValueError, TypeError, KeyError, AttributeError, IndexError) as e:
        raise Problem(f"This design can't be built: {str(e).splitlines()[0] if str(e) else type(e).__name__}")


# ------------------------------------------------------------------ 3D view
def shapes(model):
    """What the browser needs to draw everything except the floor."""
    ids = [i for i in range(model.ngeom) if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_PLANE]
    return ids, [dict(name=model.geom(i).name, type=int(model.geom_type[i]),
                      size=np.round(model.geom_size[i], 4).tolist(),
                      color=np.round(model.geom_rgba[i][:3], 3).tolist()) for i in ids]


def poses(data, ids):
    out, q = [], np.zeros(4)
    for i in ids:
        mujoco.mju_mat2Quat(q, data.geom_xmat[i])
        out += [*data.geom_xpos[i], *q]
    return np.round(out, 4).tolist()


def preview(name, cfg):
    robot = build(name, cfg)
    data = mujoco.MjData(robot.model)
    data.qpos[2] = robot.stand_height
    data.qpos[7:7 + len(robot.joints)] = [j.stand for j in robot.joints]
    mujoco.mj_forward(robot.model, data)
    ids, geoms = shapes(robot.model)
    return dict(check(robot), shapes=geoms, poses=poses(data, ids))


def trained_robot(folder, name, obstacles=()):
    """The robot as it was when training started, even if the design changed since."""
    s = read_json(folder / "robot.json")
    return build(s["name"], s["cfg"], s["motors"], s["electronics"], obstacles) if s \
        else load_robot(name, obstacles=obstacles)


def live(name, task):
    """Yield frames of the newest snapshot, forever."""
    from stable_baselines3 import PPO
    folder, env, model, loaded, made = run_dir(name, task), None, None, None, None
    while True:
        found = [p for p in (folder / "checkpoint.zip", folder / "policy.zip") if p.exists()]
        path = max(found, key=lambda p: p.stat().st_mtime, default=None)
        stamp = path and path.stat().st_mtime
        if path and stamp != loaded:
            try:
                model = PPO.load(path, device="cpu")
            except Exception as e:  # replaced or removed while we were reading it
                yield dict(waiting=f"Couldn't read the snapshot ({type(e).__name__}); trying again.")
                time.sleep(1)
                continue
            loaded = stamp
            source = folder / "robot.json"
            version = source.stat().st_mtime if source.exists() else 0
            if env is None or version != made:
                env, made = RobotEnv(trained_robot(folder, name), task), version
                ids, geoms = shapes(env.model)
                yield dict(shapes=geoms)
        if model is None:
            yield dict(waiting="Waiting for the first snapshot, about 15 seconds after training starts.")
            time.sleep(1)
            continue
        if model.observation_space.shape != env.observation_space.shape:
            yield dict(waiting="This robot's joints changed after it was trained. Train it again to watch it.")
            time.sleep(3)
            loaded = None
            continue
        if task == "climb":
            env.level = (progress(folder) or [{}])[-1].get("stair_level", env.level)
        obs, _ = env.reset()
        i, over, due = 0, False, time.time()
        yield dict(saved=loaded, goal=env.goal.tolist() if task == "push" else None)
        while not over:
            obs, _, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
            over, i = term or trunc, i + 1
            if i % 2 == 0:
                yield dict(poses=poses(env.data, ids), at=np.round(env.data.xpos[env.torso], 3).tolist(),
                           speed=round(float(info["forward_speed"]), 2), wanted=round(float(env.speed), 2))
                due = max(due + 1 / FPS, time.time() - 0.2)
                time.sleep(max(0, due - time.time()))
        result = "Fell over" if info["fallen"] else "Reached the goal" if info.get("success") else "Stayed up"
        yield dict(result=result)
        time.sleep(0.6)


def course_run(name, task, course):
    """Send a robot round a course once, using a skill it has already learned."""
    from stable_baselines3 import PPO
    folder = run_dir(name, task)
    path = next((p for p in (folder / "policy.zip", folder / "checkpoint.zip") if p.exists()), None)
    if path is None:
        raise Problem(f"{name} hasn't learned to {task} yet. Train that first.")
    env = RobotEnv(trained_robot(folder, name, course["obstacles"]), task, randomize=False, seconds=180, course=course)
    model = PPO.load(path, device="cpu")
    if model.observation_space.shape != env.observation_space.shape:
        raise Problem("This robot's joints changed after it was trained. Train it again.")
    nav, (ids, geoms) = env.course, shapes(env.model)

    def frames():
        yield dict(shapes=geoms)
        obs, _ = env.reset(seed=0)
        i, over, due = 0, False, time.time()
        while not over:
            obs, _, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
            over, i = term or trunc, i + 1
            if i % 2 == 0 or over:
                yield dict(poses=poses(env.data, ids), at=np.round(env.data.xpos[env.torso], 3).tolist(),
                           speed=round(float(info["forward_speed"]), 2), wanted=round(float(env.speed), 2),
                           reached=nav.next, path=np.round(nav.path, 2).tolist(), time=round(i / 50, 1),
                           bumps=int(env.bumps))
                due = max(due + 1 / FPS, time.time() - 0.2)
                time.sleep(max(0, due - time.time()))
        got = f"{nav.next} of {len(nav.points)} points reached in {i / 50:.0f} s, {env.bumps} obstacle bumps"
        yield dict(done=True, result=("Finished: " if info.get("success") else "Fell over: " if info["fallen"]
                                      else "Ran out of time: ") + got)
    return frames()


# --------------------------------------------------------------------- data
def progress(folder):
    try:
        rows = (folder / "progress.jsonl").read_text().splitlines()
    except OSError:
        return []
    out = []
    for r in rows:
        try:
            out.append(json.loads(r))
        except ValueError:
            pass  # last line still being written
    return out


def state():
    for c in children[:]:
        if c.poll() is not None:
            children.remove(c)
    motors, electronics = load_parts()
    mine = {k: list((yaml.safe_load(p.read_text()) or {}) if (p := ROOT / "parts" / f"my_{k}.yaml").exists() else {})
            for k in PART_FIELDS}
    robots = []
    for p in sorted(ROBOTS.glob("*.yaml")):
        skills = {}
        for t in TASKS:
            f = run_dir(p.stem, t)
            job = active(f)
            if job or (f / "policy.zip").exists():
                skills[t] = dict(trained=(f / "policy.zip").exists(), job=job and job["kind"])
        robots.append(dict(name=p.stem, example=p.stem in EXAMPLES, skills=skills))
    return dict(robots=robots, motors=motors, electronics=electronics, mine=mine, tasks=TASKS,
                courses=sorted(p.stem for p in COURSES.glob("*.yaml")))


def run_info(name, task):
    folder = run_dir(name, task)
    snap = read_json(folder / "robot.json")
    try:
        log = (folder / "log.txt").read_text()[-1500:]
    except OSError:
        log = ""
    current = ROBOTS / f"{name}.yaml"
    return dict(progress=progress(folder), job=active(folder), trained=(folder / "policy.zip").exists(),
                test=read_json(folder / "test.json"), log=log,
                changed=bool(snap and current.exists() and snap != json.loads(json.dumps(load_source(name)))))


def save_robot(name, cfg, replace):
    clean_name(name)
    if name in EXAMPLES:
        raise Problem(f"'{name}' is a supplied example and stays as it is. Save under another name.", 409)
    path = ROBOTS / f"{name}.yaml"
    if path.exists() and not replace:
        raise Problem(f"You already have a robot called '{name}'.", 409)
    build(name, cfg)
    write_atomic(path, yaml.safe_dump(json.loads(json.dumps(cfg)), sort_keys=False, default_flow_style=None, width=140))


def save_part(kind, name, part):
    if kind not in PART_FIELDS:
        raise Problem("Unknown parts list", 404)
    clean_name(name)
    path = ROOT / "parts" / f"my_{kind}.yaml"
    mine = (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}
    if part is None:
        mine.pop(name, None)
    else:
        for f in PART_FIELDS[kind]:
            v = part.get(f)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 1e5:
                raise Problem(f"{f.replace('_', ' ')} must be a number above 0")
        if kind == "motors" and part["continuous_torque"] > part["peak_torque"]:
            raise Problem("Continuous torque can't be higher than peak torque")
        size = part.get("size")
        if size is not None and not (len(size) == (2 if kind == "motors" else 3) and all(
                isinstance(v, (int, float)) and v > 0 for v in size)):
            raise Problem("Every size must be a number above 0")
        mine[name] = part
    write_atomic(path, yaml.safe_dump(mine, sort_keys=False, default_flow_style=None))


def load_course(name):
    path = COURSES / f"{clean_name(name)}.yaml"
    if not path.exists():
        raise Problem(f"There's no course called '{name}'.", 404)
    return clean(yaml.safe_load(path.read_text()))


def save_course(name, course, replace):
    path = COURSES / f"{clean_name(name)}.yaml"
    if course is None:
        return path.unlink(missing_ok=True)
    course = clean(course)
    if path.exists() and not replace:
        raise Problem(f"You already have a course called '{name}'.", 409)
    COURSES.mkdir(exist_ok=True)
    write_atomic(path, yaml.safe_dump(course, sort_keys=False, default_flow_style=None))


def start(kind, body):
    name, task = clean_name(body.get("robot")), known_task(body.get("task"))
    folder = run_dir(name, task)
    load_robot(name)
    if any_active() or any(c.poll() is None for c in children):
        raise Problem("Something is already training or being tested. Stop it first, or wait for it to finish.", 409)
    cmd = [sys.executable, "-u", "-m", "trainsim", kind, name, task]
    if kind == "train":
        steps = body.get("steps")
        if not isinstance(steps, int) or not 10_000 <= steps <= 1_000_000_000:
            raise Problem("Practice steps must be a whole number of at least 10,000")
        cmd += ["--steps", str(steps)]
        if body.get("from"):
            cmd += ["--from", known_task(body["from"])]
        if (folder / "policy.zip").exists():
            if not body.get("overwrite"):
                raise Problem("This skill is already trained.", 409)
            cmd += ["--overwrite"]
    else:
        if not (folder / "policy.zip").exists():
            raise Problem("Train this skill first.")
        cmd += ["--no-video"]
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "log.txt", "w") as log:
        # Its own session, so closing the dashboard doesn't stop the training.
        children.append(subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True))


def stop(body):
    job = active(run_dir(clean_name(body.get("robot")), known_task(body.get("task"))))
    if not job:
        raise Problem("It isn't running.", 409)
    os.kill(job["pid"], signal.SIGINT)


# --------------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, status=200, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + ("" if kind == "application/json" else "; charset=utf-8"))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def handle_safely(self, fn):
        try:
            fn()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the tab was closed
        except Problem as e:
            self.reply({"error": str(e)}, e.status)
        except (RobotError, CourseError) as e:
            self.reply({"error": str(e)}, 400)
        except Exception as e:
            self.reply({"error": f"Unexpected problem: {type(e).__name__}: {e}"}, 500)

    def do_GET(self):
        self.handle_safely(self.get)

    def do_POST(self):
        self.handle_safely(self.post)

    def get(self):
        parts = [unquote(p) for p in urlparse(self.path).path.strip("/").split("/")]
        if parts[0] != "api":
            path = WEB / (parts[0] or "index.html")
            if len(parts) > 1 or path.name not in {p.name for p in WEB.iterdir()}:
                raise Problem("Not found", 404)
            return self.reply(path.read_bytes(), kind=TYPES[path.suffix])
        match parts[1:]:
            case ["state"]:
                self.reply(state())
            case ["robot", name]:
                self.reply(load_source(clean_name(name))["cfg"])
            case ["robot", name, "file"]:
                load_source(clean_name(name))
                self.reply((ROBOTS / f"{name}.yaml").read_bytes(), kind="text/yaml")
            case ["run", name, task]:
                self.reply(run_info(clean_name(name), known_task(task)))
            case ["live", name, task]:
                self.stream(live(clean_name(name), known_task(task)))
            case ["course", name]:
                self.reply(load_course(name))
            case ["course", course, "run", name, task]:
                if task not in ("walk", "run"):
                    raise Problem("Courses use the walk or run skill.")
                self.stream(course_run(clean_name(name), task, load_course(course)))
            case _:
                raise Problem("Not found", 404)

    def stream(self, events):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            for e in events:
                self.wfile.write(b"data: " + json.dumps(e).encode() + b"\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # headers are gone, so report it in the stream
            self.wfile.write(b"data: " + json.dumps({"waiting": f"Viewer problem: {e}"}).encode() + b"\n\n")

    def post(self):
        # Other websites can't send this type without permission, so they can't drive the dashboard.
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            raise Problem("Expected JSON", 415)
        size = int(self.headers.get("Content-Length") or 0)
        if size > 1_000_000:
            raise Problem("That file is too big for a robot design.", 413)
        try:
            body = json.loads(self.rfile.read(size))
        except ValueError:
            raise Problem("Expected JSON")
        if not isinstance(body, dict):
            raise Problem("Expected JSON")
        result = {}
        action = urlparse(self.path).path
        if action == "/api/preview":
            return self.reply(preview("design", body.get("cfg")))
        with lock:
            if action == "/api/save":
                save_robot(body.get("name"), body.get("cfg"), body.get("replace"))
            elif action == "/api/upload":
                try:
                    cfg = yaml.safe_load(body.get("text") or "")
                except yaml.YAMLError as e:
                    raise Problem(f"That isn't a readable YAML file: {str(e).splitlines()[0]}")
                if not isinstance(cfg, dict) or "torso" not in cfg or "limbs" not in cfg:
                    raise Problem("That isn't a robot design: it needs 'torso' and 'limbs' sections.")
                save_robot(body.get("name"), cfg, body.get("replace"))
            elif action == "/api/delete":
                name = clean_name(body.get("name"))
                if name in EXAMPLES:
                    raise Problem("The supplied examples can't be deleted.")
                if any(active(run_dir(name, t)) for t in TASKS):
                    raise Problem("It is training right now. Stop that first.", 409)
                (ROBOTS / f"{name}.yaml").unlink(missing_ok=True)
            elif action == "/api/part":
                save_part(body.get("kind"), body.get("name"), body.get("part"))
            elif action in ("/api/train", "/api/play"):
                start(action.rsplit("/", 1)[1], body)
            elif action == "/api/course":
                save_course(body.get("name"), body.get("course"), body.get("replace"))
            elif action == "/api/stop":
                stop(body)
            else:
                raise Problem("Not found", 404)
        self.reply(result)


def serve(port):
    import torch
    torch.set_num_threads(1)  # leave the CPU to training
    # Only this machine can connect; VS Code forwards the port to your browser.
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        raise RobotError(f"Port {port} is in use. Is the dashboard already open? Otherwise add --port {port + 1}")
    server.daemon_threads = True
    print(f"Dashboard: http://localhost:{port}   (Ctrl-C closes it; training carries on)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
