"""Fast array interface to the official Battle-Zones environment.

The engine, map layout, rewards and mirroring are those of ``battle_zones``; this module only
skips the per-agent PettingZoo dictionaries, which cost most of the time of an environment step.
Team 0 is red, team 1 is blue. The engine moves red first, then blue, as the official ``step`` does.

``FastEnv``  one match.    ``VecEnv``  many matches stepped together, with automatic reset.

Observations are kept as two raw arrays so they can be assembled on the GPU:
    view  (..., 81, 13, 13, 5)  engine channels
    zone  (..., 81, 13, 13, 2)  red / green squares
``assemble(view, zone)`` gives the official (..., 81, 13, 13, 7) observation, mirrored for blue.
"""
import numpy as np

import battle_zones as bz

N = 81                # agents per team
R = 6                 # view radius
S = 2 * R + 1         # view side
_d = np.arange(-R, R + 1)
VIEW_MASK = ((_d[:, None] ** 2 + _d[None, :] ** 2) <= R * R).astype(np.float32)


def assemble(view, zone):
    """Official observations from raw arrays of shape (..., 2 teams, 81, 13, 13, channels).

    Works for numpy arrays and torch tensors. The blue team (team index 1) is mirrored left/right.
    """
    if isinstance(view, np.ndarray):
        obs = np.concatenate([view, zone], axis=-1)
        obs[..., 1, :, :, :, :] = obs[..., 1, :, :, ::-1, :].copy()
        return obs
    import torch
    obs = torch.cat([view, zone], dim=-1)
    return torch.stack([obs[..., 0, :, :, :, :], obs[..., 1, :, :, :, :].flip(-2)], dim=-5)


class FastEnv:
    """One match. Actions are own-centric (the policy's own view), like in the official env."""

    def __init__(self, setting="hard", seed=None, max_cycles=500, **reward_args):
        self.env = bz.parallel_env(setting, max_cycles=max_cycles, seed=seed, **reward_args)
        self.gw = self.env.env
        self.handles = self.env.handles
        self.max_cycles = max_cycles
        self.slots = [np.arange(N), np.arange(N)]

    def reset(self, seed=None):
        self.env.reset(seed=seed)
        self.t = 0
        self.slots = [np.arange(N), np.arange(N)]
        # zone crop for every cell an agent can stand on: (cells, 13, 13, 2)
        pad = self.env._zone_pad
        W = self.env.map_size
        crops = np.lib.stride_tricks.sliding_window_view(pad, (S, S), axis=(0, 1))
        crops = crops[:W, :W].transpose(0, 1, 3, 4, 2) * VIEW_MASK[None, None, :, :, None]
        self._zone_table = crops.reshape(W * W, S, S, 2).astype(np.float32)
        self._W = W

    def observe(self, view, zone, alive):
        """Write raw observations into (2, 81, 13, 13, 5), (2, 81, 13, 13, 2) and (2, 81)."""
        for t, h in enumerate(self.handles):
            slots = self.slots[t]
            alive[t] = False
            view[t] = 0.0
            zone[t] = 0.0
            if len(slots):
                v, _ = self.gw.get_observation(h)
                pos = self.gw.get_pos(h)
                view[t, slots] = v
                zone[t, slots] = self._zone_table[pos[:, 1] * self._W + pos[:, 0]]
                alive[t, slots] = True

    def step(self, actions):
        """actions (2, 81) int. Returns rewards (2, 81), died (2, 81), finished, truncated."""
        for t, h in enumerate(self.handles):      # red first, then blue: same order as the official step
            a = np.asarray(actions[t], dtype=np.int32)[self.slots[t]]
            if t == 1:
                a = bz.MIRROR_ACTION[a]
            self.gw.set_action(h, np.ascontiguousarray(a, dtype=np.int32))
        self.gw.step()
        self.t += 1
        rewards = np.zeros((2, N), np.float32)
        died = np.zeros((2, N), bool)
        for t, h in enumerate(self.handles):
            slots = self.slots[t]
            if len(slots):
                rewards[t, slots] = self.gw.get_reward(h)
                ok = self.gw.get_alive(h)
                died[t, slots[~ok]] = True
                self.slots[t] = slots[ok]
        self.gw.clear_dead()
        red, blue = self.alive_counts()
        eliminated = min(red, blue) == 0
        truncated = (not eliminated) and self.t >= self.max_cycles
        return rewards, died, eliminated or truncated, truncated

    def alive_counts(self):
        return len(self.slots[0]), len(self.slots[1])

    def stats(self):
        red, blue = self.alive_counts()
        return dict(red_alive=red, blue_alive=blue, red_kills=N - blue, red_deaths=N - red,
                    frames=self.t, winner="red" if red > blue else "blue" if blue > red else "draw")


class VecEnv:
    """``n`` matches stepped in lockstep. Finished matches reset automatically."""

    def __init__(self, n, setting="hard", seed=0, max_cycles=500, **reward_args):
        self.envs = [FastEnv(setting, seed=seed + i, max_cycles=max_cycles, **reward_args) for i in range(n)]
        self.n = n
        self.view = np.zeros((n, 2, N, S, S, 5), np.float32)
        self.zone = np.zeros((n, 2, N, S, S, 2), np.float32)
        self.alive = np.zeros((n, 2, N), bool)

    def reset(self, seed=None):
        for i, e in enumerate(self.envs):
            e.reset(None if seed is None else seed + i)
            e.observe(self.view[i], self.zone[i], self.alive[i])

    def step(self, actions):
        """actions (n, 2, 81). Returns rewards, died, finished (n,), truncated (n,), list of (env, stats)."""
        rewards = np.zeros((self.n, 2, N), np.float32)
        died = np.zeros((self.n, 2, N), bool)
        finished = np.zeros(self.n, bool)
        truncated = np.zeros(self.n, bool)
        episodes = []
        for i, e in enumerate(self.envs):
            rewards[i], died[i], finished[i], truncated[i] = e.step(actions[i])
            if finished[i]:
                episodes.append((i, e.stats()))
                e.reset()
            e.observe(self.view[i], self.zone[i], self.alive[i])
        return rewards, died, finished, truncated, episodes
