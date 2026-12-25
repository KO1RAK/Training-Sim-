"""python -m trainsim <check|train|play|parts|export> ..."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from .check import check, verdict
from .env import TASKS, RobotEnv
from .jobs import active, marker, run_dir, write_atomic
from .robot import RobotError, load_parts, load_robot, load_source


def table(rows, head):
    rows = [[str(c) for c in r] for r in rows]
    w = [max(len(r[i]) for r in [head, *rows]) for i in range(len(head))]
    for r in [head, ["-" * x for x in w], *rows]:
        print("  ".join(c.ljust(x) for c, x in zip(r, w)).rstrip())


def cmd_check(a):
    r = check(load_robot(a.robot))
    print(f"\n{r['name']}: {r['mass']:.2f} kg, {len(r['joints'])} motors, "
          f"torso {r['height']:.2f} m up, legs {r['leg']:.2f} m\n")
    table([[j["joint"], j["motor"], f"{j['torque']:.2f}", f"{j['continuous']:.2f}", f"{j['load']:.0%}", j["verdict"]]
           for j in r["joints"]],
          ["joint", "motor", "standing Nm", "continuous Nm", "walking load*", "verdict"])
    print("\n* Rough guide: standing torque x1.5 for legs, since each leg carries about double when"
          "\n  others lift, then rests. Running, climbing and landing need more; `play` measures them.")
    if not r["balanced"]:
        print("\nIts weight is not above its feet, so it would tip over standing still."
              "\nMove the battery, or change the stand angles.")
    weak = [j["joint"] for j in r["joints"] if j["verdict"] == "TOO WEAK"]
    if weak:
        print(f"\nToo weak: {', '.join(weak)}\nTry a stronger motor, `gear`, `count: 2`, or less weight.")


def cmd_parts(a):
    motors, electronics = load_parts()
    table([[k, m["mass"], m["peak_torque"], m["continuous_torque"], m["max_speed"]] for k, m in motors.items()],
          ["motor", "kg", "peak Nm", "continuous Nm", "max rad/s"])
    print()
    table([[k, e["mass"]] for k, e in electronics.items()], ["electronics", "kg"])


def cmd_export(a):
    robot = load_robot(a.robot)
    out = Path(a.out or f"{robot.name}.xml")
    out.write_text(robot.xml)
    print(f"Wrote {out}")


def cmd_train(a):
    import signal

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecMonitor

    from .vec import RobotVecEnv

    robot = load_robot(a.robot)  # fail early, with a readable message
    out = run_dir(a.robot, a.task)
    start = None
    if a.start_from:
        start = run_dir(a.robot, a.start_from) / "policy.zip"
        if not start.exists():
            raise RobotError(f"No trained '{a.start_from}' skill for {robot.name} yet ({start})")
    if (out / "policy.zip").exists() and not a.overwrite:
        raise RobotError(f"{out} already holds a trained policy. Add --overwrite to replace it.")
    if active(out):
        raise RobotError(f"{robot.name} is already busy with '{a.task}'.")
    out.mkdir(parents=True, exist_ok=True)
    # Stopping must work even when started in the background, where Ctrl-C is ignored.
    signal.signal(signal.SIGINT, signal.default_int_handler)

    def save(model, name):  # never leaves a half-written file for a viewer to trip on
        model.save(out / f"{name}.tmp.zip")
        os.replace(out / f"{name}.tmp.zip", out / f"{name}.zip")

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.t0 = self.shown = time.time()
            self.done, self.good = [], []
            self.level = 0.0

        # Simulating keeps every core busy, so the network only gets one then.
        def _on_rollout_start(self):
            torch.set_num_threads(1)

        def _on_rollout_end(self):
            torch.set_num_threads(os.cpu_count() or 1)

        def _on_step(self):
            for d, info in zip(self.locals["dones"], self.locals["infos"]):
                if d:
                    self.done.append(not info["fallen"])
                    self.good.append(info.get("success", False))
            if time.time() - self.shown > 15:
                self.report()
            return True

        def report(self, final=False):
            self.shown = time.time()
            ep = self.model.ep_info_buffer
            if not ep:
                return
            el = self.shown - self.t0
            row = dict(steps=self.num_timesteps, seconds=round(el),
                       reward=round(float(np.mean([e["r"] for e in ep])), 2),
                       episode_seconds=round(float(np.mean([e["l"] for e in ep])) / 50, 1),
                       stayed_up=round(float(np.mean(self.done[-100:])), 2))
            if a.task in ("climb", "push"):
                row["success"] = round(float(np.mean(self.good[-100:])), 2)
            if a.task == "climb":
                if not final:  # the robots may have been interrupted mid-step
                    self.level = float(np.mean(self.training_env.get_attr("level")))
                row["stair_level"] = round(self.level, 2)
            with open(out / "progress.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            left = el / self.num_timesteps * max(a.steps - self.num_timesteps, 0)
            print("  ".join(f"{k}={v}" for k, v in row.items()), f" ~{left / 60:.0f} min left", flush=True)
            save(self.model, "checkpoint")

    for old in ("progress.jsonl", "checkpoint.zip", "test.json"):
        (out / old).unlink(missing_ok=True)
    # Keep a copy of the exact robot this policy was trained on.
    write_atomic(out / "robot.json", json.dumps(load_source(a.robot)))
    venv = VecMonitor(RobotVecEnv(a.robot, a.task, a.envs, a.seed))
    args = dict(learning_rate=3e-4, n_steps=256, batch_size=2048, n_epochs=5, gamma=0.99,
                gae_lambda=0.95, clip_range=0.2, ent_coef=0.002, target_kl=0.03)
    if start:
        model = PPO.load(start, env=venv, device="cpu", **args)
        with torch.no_grad():  # explore again
            model.policy.log_std.clamp_(min=-1.2)
    else:
        model = PPO("MlpPolicy", venv, device="cpu", seed=a.seed, **args, policy_kwargs=dict(
            net_arch=[256, 128], activation_fn=torch.nn.ELU, log_std_init=-0.7))
    cb = Progress()
    with marker(out, kind="train", steps=a.steps):
        try:
            model.learn(a.steps, callback=cb)
        except KeyboardInterrupt:
            print("\nStopped early; saving what it has learned so far.")
        cb.report(final=True)
        save(model, "policy")
    venv.close()
    print(f"Saved {out / 'policy.zip'}\nNext: python -m trainsim play {a.robot} {a.task}")


def cmd_dashboard(a):
    from .dashboard import serve
    serve(a.port)


def cmd_play(a):
    from stable_baselines3 import PPO

    out = run_dir(a.robot, a.task)
    policy = out / "policy.zip"
    if not policy.exists():
        raise RobotError(f"Nothing trained yet. Run: python -m trainsim train {a.robot} {a.task}")
    level = a.difficulty if a.task == "climb" else None
    env = RobotEnv(a.robot, a.task, randomize=True, difficulty=level)
    model = PPO.load(policy, device="cpu")
    if model.observation_space.shape != env.observation_space.shape:
        raise RobotError("The robot's joints have changed since this was trained. Train it again.")

    if out.joinpath("robot.json").exists() and json.loads(out.joinpath("robot.json").read_text()) != load_source(a.robot):
        print("Note: this robot's design or parts have changed since it was trained.")
    falls = wins = 0
    speeds, wanted, loads = [], [], []
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=1000 + ep)
        over = False
        while not over:
            obs, _, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
            speeds.append(info["forward_speed"])
            wanted.append(env.speed)
            over = term or trunc
        falls += info["fallen"]
        wins += info.get("success", False)
        loads.append(env.motor_report())
    print(f"\n{env.robot.name} / {a.task}: {a.episodes} tries with randomised floors, weights and shoves"
          + (f", stairs {env.step_height * 100:.1f} cm" if a.task == "climb" else ""))
    print(f"  fell:     {falls}/{a.episodes}")
    if a.task in ("climb", "push"):
        print(f"  finished: {wins}/{a.episodes}")
    print(f"  speed:    {np.mean(speeds):.2f} m/s (asked for {np.mean(wanted):.2f})\n")
    heat, peak, limit = np.mean(loads, 0)
    write_atomic(out / "test.json", json.dumps(dict(
        episodes=a.episodes, falls=falls, finished=wins if a.task in ("climb", "push") else None,
        speed=float(np.mean(speeds)), wanted=float(np.mean(wanted)),
        stair_cm=env.step_height * 100 if a.task == "climb" else None,
        joints=[dict(joint=j.name, motor=j.motor, heat=float(h), peak=float(p), limit=float(l), verdict=verdict(h))
                for j, h, p, l in zip(env.robot.joints, heat, peak, limit)])))
    table([[j.name, j.motor, f"{h:.0%}", f"{p:.0%}", f"{l:.0%}", verdict(h)]
           for j, h, p, l in zip(env.robot.joints, heat, peak, limit)],
          ["joint", "motor", "heat load", "peak torque used", "time at limit", "verdict"])
    print("\nHeat load over 100% means the real motor would overheat doing this for long.")
    if not a.no_video:
        record(env, model, out / "video.mp4")


def record(env, model, path):
    import imageio
    try:
        renderer = mujoco.Renderer(env.model, 360, 640)
    except Exception as e:  # drivers fail in many different ways
        print(f"\nNo video: this machine can't render ({type(e).__name__})."
              "\nOn Linux without a GPU: sudo apt-get install libosmesa6")
        return
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 5.5 * env.robot.stand_height + 0.3, -15, 125
    obs, _ = env.reset(seed=7)
    with imageio.get_writer(path, fps=25, macro_block_size=8) as video:
        over, i = False, 0
        while not over:
            obs, _, term, trunc, _ = env.step(model.predict(obs, deterministic=True)[0])
            over, i = term or trunc, i + 1
            if i % 2 == 0:
                cam.lookat[:] = env.data.xpos[env.torso] * (1, 1, 0.8)
                renderer.update_scene(env.data, cam)
                video.append_data(renderer.render())
    renderer.close()
    print(f"\nVideo: {path}")


def main():
    p = argparse.ArgumentParser(prog="python -m trainsim", description="Train robots before you build them.")
    sub = p.add_subparsers(required=True)

    def add(name, fn, help):
        s = sub.add_parser(name, help=help)
        s.set_defaults(fn=fn)
        return s

    add("parts", cmd_parts, "list the parts you can use")
    s = add("check", cmd_check, "weigh the robot and see if its motors are strong enough")
    s.add_argument("robot")
    s = add("export", cmd_export, "write the robot as a MuJoCo XML file")
    s.add_argument("robot")
    s.add_argument("--out")
    s = add("train", cmd_train, "teach a robot a skill")
    s.add_argument("robot")
    s.add_argument("task", choices=TASKS)
    s.add_argument("--steps", type=int, default=3_000_000)
    s.add_argument("--from", dest="start_from", choices=TASKS, help="start from an already trained skill")
    s.add_argument("--envs", type=int, default=32, help="robots practising at once")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--overwrite", action="store_true")
    s = add("dashboard", cmd_dashboard, "design, train and watch robots in your browser")
    s.add_argument("--port", type=int, default=8000)
    s = add("play", cmd_play, "test a trained skill, report motor load, save a video")
    s.add_argument("robot")
    s.add_argument("task", choices=TASKS)
    s.add_argument("--episodes", type=int, default=10)
    s.add_argument("--difficulty", type=float, default=0.5, help="stair height, 0-1 (climb only)")
    s.add_argument("--no-video", action="store_true")
    a = p.parse_args()
    try:
        a.fn(a)
    except RobotError as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
