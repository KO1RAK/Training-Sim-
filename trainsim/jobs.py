"""Where training results live, and which jobs are running right now."""
import json
import os
from contextlib import contextmanager
from pathlib import Path

from .robot import ROOT

RUNS = ROOT / "runs"


def run_dir(robot, task):
    return RUNS / f"{Path(robot).stem}_{task}"


def write_atomic(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


@contextmanager
def marker(folder, **about):
    """Note that this process is working in a folder, so the dashboard can see it."""
    path = folder / "job.json"
    write_atomic(path, json.dumps(dict(pid=os.getpid(), **about)))
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def alive(pid):
    proc = Path("/proc")
    if proc.exists():  # also guards against the number being reused by another program
        try:
            return b"trainsim" in (proc / str(pid) / "cmdline").read_bytes()
        except OSError:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def active(folder):
    job = read_json(folder / "job.json")
    return job if job and alive(job["pid"]) else None


def any_active():
    for path in RUNS.glob("*/job.json"):
        job = active(path.parent)
        if job:
            return job
    return None
