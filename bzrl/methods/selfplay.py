"""Self-play shared by MAPPO and VDN: the matches, the opponents, the clock and the training log.

Opponents are the current policy and its own past versions. Optional (off by default, ``bot_fraction``):
some matches against scripted heuristics written by the team (``heuristics.py``, ``bots.py``).
The staff base policy and the Subtask B baselines are never used for training.

Optional (off by default, ``league``): a fixed league of the team's own earlier trained models
(TorchScript files), played in the past-version matches with probability ``league_prob``;
``league_pfsp`` picks more often the members the learner beats least often.

Optional reward changes (off by default): ``end_bonus`` gives every agent alive at the end of a match
end_bonus * (own survivors - enemy survivors) / 81, to value keeping troops alive.
"""
import copy
import io
import json
import sys
import time

import numpy as np
import torch

from bzrl.env.par_env import N, ParEnv

_d = torch.arange(-6, 7).float()
CLOSENESS = 1 - torch.hypot(_d[:, None], _d[None, :]) / 9        # 1 next to the agent, lower further away


def save_actor(actor, path):
    actor = copy.deepcopy(actor).float().cpu().eval()
    torch.jit.save(torch.jit.trace(actor, torch.zeros(2, 13, 13, 7)), path)


class SelfPlay:
    """One policy controls both teams. In some matches one team is a past version instead.

    while sp.running():                    starts an iteration
        ... reward, done = sp.step(act)    plays one step, sp.obs / sp.alive / sp.world / sp.learner are updated
        sp.finish(actor, entropy=...)      ends the iteration: past versions, snapshots, log
    """

    def __init__(self, setting, minutes, seed, cfg, deadline=None, snapshot=None, log_every=30):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)
        self.dev = dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.start = self.last = time.monotonic()
        self.deadline = min(self.start + minutes * 60, deadline or float("inf"))
        self.cfg, self.snapshot, self.log_every = cfg, snapshot, log_every
        self.n = n = cfg["n_envs"]
        self.env = ParEnv(n, setting, seed * 1000 + 1, **cfg["reward_args"])
        self.close = CLOSENESS.to(dev)

        # matches against a past version: the learner plays red in a share red_fraction of them (default 2/3)
        red = cfg.get("red_fraction", 2 / 3)
        self.n_past = int(n * cfg["past_fraction"])
        self.past_side = torch.zeros((n, 2), dtype=torch.bool, device=dev)
        for i in range(self.n_past):
            if "red_fraction" in cfg:
                self.past_side[i, 1 if (i + 0.5) / max(1, self.n_past) < red else 0] = True
            else:                                               # original layout, keeps old runs reproducible
                self.past_side[i, 0 if i % 3 == 2 else 1] = True
        self.agent_past = self.past_side[:, :, None].expand(n, 2, N)
        self.pool, self.past, self.average = [], None, None
        # fixed league of the team's own earlier models, (name, TorchScript actor)
        self.league = [(path, torch.jit.load(io.BytesIO(open(path, "rb").read()), map_location=dev).eval())
                       for path in cfg.get("league", [])]
        self.league_prob = cfg.get("league_prob", 0.5) if self.league else 0.0
        self.past_name = None

        # matches against scripted heuristics (envs n_past .. n_past + n_bot), same red share for the learner
        self.n_bot = int(n * cfg.get("bot_fraction", 0.0))
        self.bot_side = torch.zeros((n, 2), dtype=torch.bool, device=dev)
        self.bot_of = []
        if self.n_bot:
            from bzrl.baselines.bots import make_bots
            from bzrl.baselines.heuristics import make_heuristics
            pool = {**make_heuristics(seed=seed + 7), **make_bots(seed=seed + 7)}
            self.bots = [pool[k] for k in cfg.get("bot_names", ["focus", "flank", "kite", "rush", "retreat"])]
            for k in range(self.n_bot):
                i = self.n_past + k
                self.bot_side[i, 1 if (k + 0.5) / self.n_bot < red else 0] = True
                self.bot_of.append(k % len(self.bots))
        self.agent_bot = self.bot_side[:, :, None].expand(n, 2, N)

        self.games = dict(mirror=[], past=[], bot=[], league={})
        self.history, self.steps, self.it, self.saved = [], 0, 0, 0
        self.clock = dict(env=0.0, act=0.0, learn=0.0)
        self._observe()

    def _observe(self):
        a, n, dev = self.env.a, self.n, self.dev
        self.obs = torch.from_numpy(a["obs"]).to(dev)                          # uint8, value * 255
        self.alive = torch.from_numpy(a["alive"]).to(dev).bool()
        self.world = torch.cat([torch.from_numpy(a["state"]).to(dev).flatten(2),
                                torch.from_numpy(a["clock"]).to(dev)[:, None, None].expand(n, 2, 1)], 2)
        # how close the nearest visible enemy is, 0 if none is visible
        self.phi = ((self.obs[..., 3] > 0) * self.close).flatten(-2).amax(-1)

    @property
    def learner(self):
        """Agents that are alive and controlled by the policy being trained."""
        mine = self.alive & ~self.agent_bot
        return mine & ~self.agent_past if self.past is not None else mine

    def running(self):
        now = time.monotonic()
        if now >= self.deadline - 2:
            return False
        self.it += 1
        self.frac = min(1.0, (now - self.start) / (self.deadline - self.start))
        if self.it % 10 == 1 and (self.pool or self.league):
            if self.league and (not self.pool or self.rng.random() < self.league_prob):
                w = np.ones(len(self.league))
                if self.cfg.get("league_pfsp"):          # prefer the members the learner beats least often
                    won = [np.mean(self.games["league"].get(k, [0.5])[-30:]) for k, _ in self.league]
                    w = (1 - np.array(won)) ** 2 + 0.05
                self.past_name, self.past = self.league[self.rng.choice(len(self.league), p=w / w.sum())]
            else:
                self.past_name, self.past = None, self.pool[self.rng.integers(len(self.pool))]
        if self.it % 10 == 1 and self.n_bot:                  # rotate which heuristic each bot match uses
            shift = int(self.rng.integers(len(self.bots)))
            self.bot_of = [(k + shift) % len(self.bots) for k in range(self.n_bot)]
        self._t = now
        return True

    def step(self, act):
        """``act``: (n, 2, N) actions of the current policy. Returns the shaped reward and which agents ended."""
        if self.past is not None and self.n_past:
            j = (self.alive & self.agent_past).flatten().nonzero().squeeze(1)
            fp16 = self.dev.type == "cuda" and self.past_name is None       # league files run in float32
            with torch.no_grad(), torch.autocast(self.dev.type, torch.float16, enabled=fp16):
                logits = self.past(self.obs.flatten(0, 2)[j].float() / 255)
            act.view(-1)[j] = torch.distributions.Categorical(logits=logits.float()).sample()
        send = act.to(torch.uint8).cpu().numpy()
        if self.n_bot:
            lo, hi = self.n_past, self.n_past + self.n_bot
            side = self.bot_side[lo:hi].int().argmax(1).cpu().numpy()
            obs = self.obs[lo:hi].cpu().numpy()
            for k in range(self.n_bot):
                t = side[k]
                send[lo + k, t] = self.bots[self.bot_of[k]].act(obs[k, t].astype(np.float32) / 255)
        alive_before = self.alive
        t1 = time.monotonic()
        self.env.send(send)
        a = self.env.wait()
        t2 = time.monotonic()
        finished = torch.from_numpy(a["finished"]).to(self.dev).bool()
        self.finished = finished  # Cờ kết thúc trận của bước vừa chạy, trước khi dùng trạng thái mới.
        done = torch.from_numpy(a["died"]).to(self.dev).bool() | finished[:, None, None]
        reward = torch.from_numpy(a["reward"]).to(self.dev)
        phi = self.phi
        self._observe()
        reward = reward + self.cfg["approach"] * (self.cfg["gamma"] * self.phi * ~done - phi)
        self.steps += self.n
        bonus = self.cfg.get("end_bonus", 0.0)
        for i in np.flatnonzero(a["finished"]):
            r, b, length = a["result"][i]
            if bonus:
                diff = torch.tensor([r - b, b - r], dtype=reward.dtype, device=self.dev) * (bonus / N)
                reward[i] += alive_before[i] * diff[:, None]
            if i >= self.n_past + self.n_bot:
                self.games["mirror"].append((r > b, 1 - b / N, 1 - r / N, length))
            elif i >= self.n_past:
                learner_red = bool(self.bot_side[i, 1])
                self.games["bot"].append(float(r > b if learner_red else b > r))
            elif self.past is not None:
                won = float(r > b if bool(self.past_side[i, 1]) else b > r)
                if self.past_name is None:
                    self.games["past"].append(won)
                else:
                    self.games["league"].setdefault(self.past_name, []).append(won)
        now = time.monotonic()
        self.clock["env"] += t2 - t1
        self.clock["act"] += t1 - self._t + now - t2
        self._t = now
        return reward, done.float()

    def finish(self, actor, **stats):
        """``stats``: numbers of this iteration for the log."""
        now = time.monotonic()
        self.clock["learn"] += now - self._t
        if self.average is None:
            self.average = copy.deepcopy(actor).eval()
        with torch.no_grad():                               # running average of the weights, steadier than the last ones
            for avg, new in zip(self.average.parameters(), actor.parameters()):
                avg.lerp_(new, 0.02)
        if self.it % 25 == 0:
            self.pool.append(copy.deepcopy(actor).eval())
            if len(self.pool) > 24:
                self.pool.pop(int(self.rng.integers(len(self.pool) - 8)))      # keep the newest, thin out the old ones
        if self.snapshot and (now - self.start) // 600 > self.saved:
            self.saved += 1
            save_actor(actor, f"{self.snapshot}_{self.saved * 10}m.pt")
        self.last_stats = stats
        if now - self.last > self.log_every or now >= self.deadline - 2:
            self._log(now, stats)

    def _log(self, now, stats):
        self.last = now
        m = np.array(self.games["mirror"][-100:], float).reshape(-1, 4).mean(0) if self.games["mirror"] else [np.nan] * 4
        p = np.mean(self.games["past"][-60:]) if self.games["past"] else np.nan
        q = np.mean(self.games["bot"][-60:]) if self.games["bot"] else np.nan
        total = sum(self.clock.values())
        lg = {k.split("/")[-2] if "/" in k else k: float(np.mean(v[-30:])) for k, v in self.games["league"].items()}
        row = dict(min=(now - self.start) / 60, it=self.it, steps=self.steps, **stats, red_win=m[0], red_kill=m[1],
                   blue_kill=m[2], length=m[3], win_vs_past=p, win_vs_bot=q,
                   **{f"win_vs_{k}": v for k, v in lg.items()})
        self.history.append({k: float(v) for k, v in row.items()})
        print(f"{row['min']:5.1f}m it {self.it} steps {self.steps} | " + " ".join(f"{k} {v:.3f}" for k, v in stats.items())
              + f" | mirror: red win {m[0]:.2f} kills {m[1]:.2f}/{m[2]:.2f} len {m[3]:.0f} | vs past {p:.2f} | vs bot {q:.2f} | league " + " ".join(f"{k} {v:.2f}" for k, v in lg.items()) + " | time "
              + " ".join(f"{k} {v / total:.0%}" for k, v in self.clock.items()), flush=True)

    def end(self):
        if self.steps and (not self.history or self.history[-1]["steps"] != self.steps):
            self._log(time.monotonic(), self.last_stats)
        self.env.close()
        if self.snapshot and self.average is not None:
            save_actor(self.average, f"{self.snapshot}_avg.pt")


def main(train):
    """Command line of both algorithms: setting minutes out.pt [seed] [key=value of CFG ...]

    Several stages train one model: ``easy,hard 20,30 easy.pt,hard.pt`` saves it after Easy, then continues it on Hard.
    ``easy.munchausen=0`` changes a setting in the Easy stage only.
    """
    args = [a for a in sys.argv[1:] if "=" not in a]
    changes = {k: json.loads(v) for k, v in (a.split("=", 1) for a in sys.argv[1:] if "=" in a)}
    state = None
    for setting, minutes, out in zip(*(a.split(",") for a in args[:3]), strict=True):
        stage = {k: v for k, v in changes.items() if "." not in k}         # easy.key=value: only in the Easy stage
        stage.update({k.split(".", 1)[1]: v for k, v in changes.items() if k.startswith(setting + ".")})
        actor, history, state = train(setting, float(minutes), int(args[3]) if len(args) > 3 else 0, snapshot=out[:-3],
                                      state=state, **stage)
        save_actor(actor, out)
        json.dump(history, open(out + ".json", "w"))
        print("saved", out, stage or "", flush=True)
