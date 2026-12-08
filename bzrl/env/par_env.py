"""Many matches stepped in parallel by several processes, for training.

Observations are stored as uint8 (value * 255) in shared memory, already mirrored for blue:
    obs    (n, 2, 81, 13, 13, 7)  the official observation
    state  (n, 2, 9, 9, 6)        coarse map for the critic only: own count/health, enemy count/health, red, green
    clock  (n,)                   fraction of the match already played
"""
import ctypes
import multiprocessing as mp
import os

import numpy as np

N = 81


def _arrays(shared, n):
    shapes = dict(obs=(n, 2, N, 13, 13, 7), state=(n, 2, 9, 9, 6), clock=(n,), alive=(n, 2, N), act=(n, 2, N),
                  reward=(n, 2, N), died=(n, 2, N), finished=(n,), result=(n, 3))
    types = dict(obs=np.uint8, alive=np.uint8, act=np.uint8, died=np.uint8, finished=np.uint8)
    return {k: np.frombuffer(shared[k], dtype=types.get(k, np.float32)).reshape(s) for k, s in shapes.items()}


def _write(env, i, a):
    """Write the observations of match ``i`` into the shared arrays."""
    maps = []
    for t, h in enumerate(env.handles):
        slots = env.slots[t]
        a["obs"][i, t] = 0
        a["alive"][i, t] = 0
        if not len(slots):
            maps.append(np.zeros((2, 81)))
            continue
        view, _ = env.gw.get_observation(h)
        pos = env.gw.get_pos(h)
        o = np.empty((len(slots), 13, 13, 7), np.uint8)
        o[..., :5] = view * 255.0 + 0.5
        o[..., 5:] = env.zone8[pos[:, 1] * env.map_w + pos[:, 0]]
        a["obs"][i, t, slots] = o[:, :, ::-1] if t else o
        a["alive"][i, t, slots] = 1
        cell = (pos[:, 1] // 5) * 9 + pos[:, 0] // 5
        maps.append(np.stack([np.bincount(cell, minlength=81), np.bincount(cell, view[:, 6, 6, 2], 81)]) / 5.0)
    for t in (0, 1):
        s = np.concatenate([maps[t], maps[1 - t], env.zone9]).reshape(6, 9, 9).transpose(1, 2, 0)
        a["state"][i, t] = s[:, ::-1] if t else s
    a["clock"][i] = env.t / env.max_cycles


def _reset(env, seed=None):
    env.reset(seed)
    env.map_w = env._W
    env.zone8 = (env._zone_table * 255).astype(np.uint8)
    inner = env.env._zone_pad[6:-6, 6:-6].astype(np.float32)
    env.zone9 = inner.reshape(9, 5, 9, 5, 2).mean((1, 3)).transpose(2, 0, 1).reshape(2, 81)


def _worker(ids, n, setting, seed, kwargs, shared, go, done):
    from bzrl.env.fast_env import FastEnv
    a = _arrays(shared, n)
    envs = {i: FastEnv(setting, seed=seed + i, **kwargs) for i in ids}
    for i, e in envs.items():
        _reset(e, seed + i)
        _write(e, i, a)
    done.release()
    while True:
        go.acquire()
        if shared["stop"].value:
            return
        for i, e in envs.items():
            a["reward"][i], a["died"][i], a["finished"][i], _ = e.step(a["act"][i])
            if a["finished"][i]:
                a["result"][i] = (*e.alive_counts(), e.t)
                _reset(e)
            _write(e, i, a)
        done.release()


class ParEnv:
    """step() = send(actions) then wait(). Finished matches restart on their own."""

    def __init__(self, n, setting="hard", seed=0, workers=None, **kwargs):
        os.environ["OMP_NUM_THREADS"] = "1"
        workers = workers or os.cpu_count()
        ctx = mp.get_context("spawn")
        size = dict(obs=n * 2 * N * 13 * 13 * 7, state=n * 2 * 486, clock=n, alive=n * 2 * N, act=n * 2 * N,
                    reward=n * 2 * N, died=n * 2 * N, finished=n, result=n * 3)
        byte = ("obs", "alive", "act", "died", "finished")
        shared = {k: ctx.RawArray(ctypes.c_uint8 if k in byte else ctypes.c_float, s) for k, s in size.items()}
        shared["stop"] = ctx.RawValue(ctypes.c_int, 0)
        self.shared, self.n, self.procs = shared, n, []
        self.go = [ctx.Semaphore(0) for _ in range(workers)]
        self.done = [ctx.Semaphore(0) for _ in range(workers)]
        for w in range(workers):
            p = ctx.Process(target=_worker, daemon=True, args=(list(range(w, n, workers)), n, setting, seed, kwargs,
                                                               shared, self.go[w], self.done[w]))
            p.start()
            self.procs.append(p)
        self.a = _arrays(shared, n)
        self.wait()

    def send(self, actions):
        self.a["act"][:] = actions
        for s in self.go:
            s.release()

    def wait(self):
        for s, p in zip(self.done, self.procs):
            while not s.acquire(timeout=30):
                assert p.is_alive(), "an environment process stopped"
        return self.a

    def close(self):
        self.shared["stop"].value = 1
        for s in self.go:
            s.release()
        for p in self.procs:
            p.join(5)
