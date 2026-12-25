import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
import yaml

from trainsim import dashboard, jobs, robot


@pytest.fixture
def call(tmp_path, monkeypatch):
    """A dashboard working on a throwaway copy of the project."""
    import shutil
    for d in ("robots", "parts", "courses"):
        shutil.copytree(robot.ROOT / d, tmp_path / d)
    monkeypatch.setattr(dashboard, "ROOT", tmp_path)
    monkeypatch.setattr(dashboard, "ROBOTS", tmp_path / "robots")
    monkeypatch.setattr(dashboard, "COURSES", tmp_path / "courses")
    monkeypatch.setattr(jobs, "RUNS", tmp_path / "runs")
    for fn in ("load_parts", "load_source", "load_robot"):
        real = getattr(robot, fn)
        monkeypatch.setattr(dashboard, fn, lambda *a, _f=real, **k: _f(*a, root=tmp_path, **k))
    server = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(path, body=None, kind="application/json"):
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}",
                                     None if body is None else json.dumps(body).encode(), {"Content-Type": kind})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                data = r.read()
                return r.status, json.loads(data) if "json" in r.headers["Content-Type"] else data
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    call.root = tmp_path
    yield call
    server.shutdown()


def test_save_reload_and_protect(call):
    cfg = call("/api/robot/quadruped")[1]
    assert call("/api/preview", dict(cfg=cfg))[1]["mass"] == pytest.approx(11.21, abs=0.01)
    assert call("/api/save", dict(name="quadruped", cfg=cfg))[0] == 409
    assert call("/api/save", dict(name="mine", cfg=cfg))[0] == 200
    assert call("/api/robot/mine")[1] == cfg
    assert call("/api/save", dict(name="mine", cfg=cfg))[0] == 409
    assert call("/api/save", dict(name="mine", cfg=cfg, replace=True))[0] == 200
    assert call("/api/delete", dict(name="mine"))[0] == 200
    assert call("/api/robot/mine")[0] == 400


@pytest.mark.parametrize("name", ["../x", "a/b", "", "A b", None])
def test_names_cannot_escape_the_folder(call, name):
    cfg = call("/api/robot/quadruped")[1]
    assert call("/api/save", dict(name=name, cfg=cfg))[0] == 400


def test_only_dashboard_files_are_served(call):
    assert call("/")[0] == 200
    for path in ("/../dashboard.py", "/%2e%2e%2fdashboard.py", "/nope.js"):
        assert call(path)[0] == 404


def test_other_websites_cannot_send_changes(call):
    assert call("/api/delete", dict(name="mine"), kind="text/plain")[0] == 415


@pytest.mark.parametrize("cfg", [None, [], {}, {"torso": 1, "limbs": 2}, {"torso": {"size": [1], "mass": 1}, "limbs": {"a": {}}}])
def test_broken_designs_get_a_message_not_a_crash(call, cfg):
    status, reply = call("/api/preview", dict(cfg=cfg))
    assert status == 400 and reply["error"]


def test_upload(call):
    text = (robot.ROOT / "robots" / "biped.yaml").read_text()
    assert call("/api/upload", dict(name="up", text=text))[0] == 200
    assert call("/api/upload", dict(name="bad", text="a: [1"))[0] == 400
    assert call("/api/upload", dict(name="bad", text="!!python/object/apply:os.getcwd []"))[0] == 400


def test_own_motor_can_be_added_and_used(call):
    part = dict(mass=0.1, peak_torque=3, continuous_torque=1, max_speed=9)
    assert call("/api/part", dict(kind="motors", name="my_servo", part=part))[0] == 200
    assert call("/api/state")[1]["motors"]["my_servo"] == part
    cfg = call("/api/robot/quadruped")[1]
    cfg["limbs"]["front_leg"]["joints"][0]["motor"] = "my_servo"
    assert call("/api/preview", dict(cfg=cfg))[0] == 200
    assert call("/api/part", dict(kind="motors", name="bad", part=dict(part, mass=-1)))[0] == 400
    assert call("/api/part", dict(kind="motors", name="bad", part=dict(part, continuous_torque=5)))[0] == 400


def test_courses(call):
    c = dict(obstacles=[dict(type="box", at=[2, 0], size=[1, 1, 1], turn=0)], points=[[4, 0]])
    assert call("/api/course", dict(name="c", course=c))[0] == 200
    assert call("/api/course/c")[1] == c
    assert yaml.safe_load((call.root / "courses" / "c.yaml").read_text()) == c
    assert call("/api/course", dict(name="d", course=dict(obstacles=[dict(type="moat")])))[0] == 400
    assert call("/api/course/c/run/biped/climb")[0] == 400


def test_training_requests_are_checked(call):
    assert call("/api/train", dict(robot="quadruped", task="fly", steps=20000))[0] == 404
    assert call("/api/stop", dict(robot="quadruped", task="walk"))[0] == 409
