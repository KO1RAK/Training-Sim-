"""Run many robots across the CPU cores.

Each worker process simulates a group of robots, so the cost of passing messages
between processes is paid once per group instead of once per robot.
"""
import multiprocessing as mp
import os

import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from .env import RobotEnv


def _worker(pipe, robot, task, count, seed):
    envs = [RobotEnv(robot, task) for _ in range(count)]
    try:
        while True:
            cmd, arg = pipe.recv()
            if cmd == "reset":
                pipe.send(np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(envs)]))
            elif cmd == "step":
                obs, rewards, dones, infos = [], [], [], []
                for env, action in zip(envs, arg):
                    o, r, term, trunc, full = env.step(action)
                    info = {}
                    if term or trunc:
                        info = {"fallen": full["fallen"], "success": full.get("success", False),
                                "terminal_observation": o, "TimeLimit.truncated": trunc and not term}
                        o = env.reset()[0]
                    obs.append(o), rewards.append(r), dones.append(term or trunc), infos.append(info)
                pipe.send((np.stack(obs), rewards, dones, infos))
            elif cmd == "get":
                pipe.send([getattr(e, arg) for e in envs])
            else:
                break
    except (EOFError, KeyboardInterrupt):
        pass


class RobotVecEnv(VecEnv):
    def __init__(self, robot, task, num_envs=32, seed=0, workers=None):
        probe = RobotEnv(robot, task)
        workers = min(num_envs, workers or os.cpu_count() or 1)
        self.groups = np.array_split(np.arange(num_envs), workers)
        # Not "fork": copying a process that already runs torch threads can hang.
        ctx = mp.get_context("spawn")
        self.pipes, self.procs = [], []
        for g in self.groups:
            ours, theirs = ctx.Pipe()
            # Offset by a wide margin so robots in different groups never share a seed.
            proc = ctx.Process(target=_worker, daemon=True,
                               args=(theirs, robot, task, len(g), seed * 100_003 + int(g[0])))
            proc.start()
            theirs.close()
            self.pipes.append(ours), self.procs.append(proc)
        super().__init__(num_envs, probe.observation_space, probe.action_space)

    def _all(self, cmd, arg=None):
        for p in self.pipes:
            p.send((cmd, arg))
        return [p.recv() for p in self.pipes]

    def reset(self):
        return np.concatenate(self._all("reset"))

    def step_async(self, actions):
        for p, g in zip(self.pipes, self.groups):
            p.send(("step", actions[g]))

    def step_wait(self):
        obs, rewards, dones, infos = zip(*[p.recv() for p in self.pipes])
        return (np.concatenate(obs), np.concatenate(rewards).astype(np.float32),
                np.concatenate(dones), [i for group in infos for i in group])

    def close(self):
        for p, proc in zip(self.pipes, self.procs):
            try:
                p.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
            proc.join(timeout=2)
            if proc.is_alive():
                proc.terminate()
        self.pipes = []

    def get_attr(self, attr_name, indices=None):
        values = [v for group in self._all("get", attr_name) for v in group]
        return [values[i] for i in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
