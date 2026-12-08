"""MAPPO with self-play: one actor plays both teams and learns from all 162 agents.

    python -m bzrl.methods.mappo hard 30 out.pt [seed]                          train for 30 minutes, save the TorchScript actor
    python -m bzrl.methods.mappo easy,hard 20,30 easy.pt,hard.pt [seed]         continue the Easy model on Hard
    python -m bzrl.methods.mappo hard 30 out.pt 1 'init="a.pt"' 'league=["a.pt","b.pt"]'   continue a saved actor against a league
"""
import io

import torch
import torch.nn as nn
import torch.nn.functional as F

from bzrl.env.par_env import N
from bzrl.methods.selfplay import SelfPlay, main

CFG = dict(
    n_envs=64, rollout=32, gamma=0.985, lam=0.95, lr=5e-4, epochs=2, minibatch=16384, clip=0.2,
    entropy=(0.01, 0.002),            # first value at the start, second at the end
    resume_lr=(0.3, 0.1), resume_entropy=(0.004, 0.002),    # continuing a trained model: share of lr, entropy, start to end
    approach=0.3,                     # potential-based reward for being close to an enemy
    past_fraction=0.25,               # share of matches against a past version
    reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
)


class Actor(nn.Module):
    """Local observation (N, 13, 13, 7) -> logits (N, 21)."""

    def __init__(self, hidden=256):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(7, 32, 3, stride=2), nn.ReLU(), nn.Conv2d(32, 64, 3), nn.ReLU(), nn.Flatten())
        self.fc = nn.Sequential(nn.Linear(64 * 4 * 4 + 7 * 5 * 5, hidden), nn.ReLU())
        self.out = nn.Linear(hidden, 21)
        nn.init.orthogonal_(self.out.weight, 0.01)
        nn.init.zeros_(self.out.bias)

    def features(self, obs):
        x = obs.permute(0, 3, 1, 2).contiguous()
        return self.fc(torch.cat([self.conv(x), x[:, :, 4:9, 4:9].flatten(1)], 1))      # + exact nearby squares

    def forward(self, obs):
        return self.out(self.features(obs))


class Model(nn.Module):
    """The actor plus a centralised critic, which also sees the whole map (training only)."""

    def __init__(self):
        super().__init__()
        self.actor = Actor()
        self.world = nn.Sequential(nn.Linear(487, 128), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(256 + 128, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, obs, world):
        h = self.actor.features(obs)
        return self.actor.out(h), self.value(torch.cat([h, self.world(world)], 1)).squeeze(-1)


def train(setting, minutes, seed=0, deadline=None, snapshot=None, log_every=30, state=None, **changes):
    """``changes`` override CFG. ``deadline``: time.monotonic() limit shared by several trainings.
    ``state``: what an earlier training returned, to continue that model."""
    cfg = {**CFG, **changes}
    sp = SelfPlay(setting, minutes, seed, cfg, deadline, snapshot, log_every)
    dev, n, T = sp.dev, sp.n, cfg["rollout"]
    amp = dev.type == "cuda"
    model = Model().to(dev)
    opt = torch.optim.Adam(model.parameters(), cfg["lr"], eps=1e-5)
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    shape = (n, 2, N)
    B = {k: torch.zeros((T, *shape), device=dev) for k in ("lp", "v", "r", "d")}
    B["obs"] = torch.zeros((T, *shape, 13, 13, 7), dtype=torch.uint8, device=dev)
    B["a"] = torch.zeros((T, *shape), dtype=torch.long, device=dev)
    B["m"] = torch.zeros((T, *shape), dtype=torch.bool, device=dev)
    B["w"] = torch.zeros((T, n, 2, 487), device=dev)
    mean, std = 0.0, 1.0                        # running scale of the returns, predicted in normalised form
    if state:
        weights, mean, std = state
        model.load_state_dict(weights)
    elif cfg.get("init"):                       # continue a saved TorchScript actor; the critic starts fresh
        saved = torch.jit.load(io.BytesIO(open(cfg["init"], "rb").read()), map_location="cpu")
        model.actor.load_state_dict(saved.state_dict())
    resumed = bool(state) or bool(cfg.get("init"))
    warmup = cfg.get("critic_warmup", 20) if cfg.get("init") and not state else 0   # iterations training only the critic

    def run():                                  # logits and value of every agent alive
        idx = sp.alive.flatten().nonzero().squeeze(1)
        with torch.no_grad(), torch.autocast(dev.type, torch.float16, enabled=amp):
            return idx, *model(sp.obs.flatten(0, 2)[idx].float() / 255, sp.world.flatten(0, 1)[idx // N])

    while sp.running():
        share, entropy = (cfg["resume_lr"], cfg["resume_entropy"]) if resumed else ((1.0, 0.1), cfg["entropy"])
        for g in opt.param_groups:
            g["lr"] = cfg["lr"] * (share[0] + (share[1] - share[0]) * sp.frac)
        ent_coef = entropy[0] + (entropy[1] - entropy[0]) * sp.frac
        for t in range(T):
            idx, logits, v = run()
            dist = torch.distributions.Categorical(logits=logits.float())
            a = dist.sample()
            act = torch.full((n * 2 * N,), 6, device=dev)
            lp, val = torch.zeros(n * 2 * N, device=dev), torch.zeros(n * 2 * N, device=dev)
            act[idx], lp[idx], val[idx] = a, dist.log_prob(a), v.float() * std + mean
            B["obs"][t], B["w"][t], B["m"][t] = sp.obs, sp.world, sp.learner
            B["a"][t], B["lp"][t], B["v"][t] = act.view(shape), lp.view(shape), val.view(shape)
            B["r"][t], B["d"][t] = sp.step(act.view(shape))

        idx, _, v = run()
        nxt = torch.zeros(n * 2 * N, device=dev)
        nxt[idx] = v.float() * std + mean
        nxt, gae = nxt.view(shape), torch.zeros(shape, device=dev)
        adv = torch.zeros_like(B["r"])
        for t in reversed(range(T)):
            keep = 1 - B["d"][t]
            gae = B["r"][t] + cfg["gamma"] * nxt * keep - B["v"][t] + cfg["gamma"] * cfg["lam"] * keep * gae
            adv[t], nxt = gae, B["v"][t]
        ret = adv + B["v"]
        valid = B["m"].flatten().nonzero().squeeze(1)
        rv = ret.flatten()[valid]
        k = 0.3 if sp.it < 10 and not state else 0.02
        mean, std = (1 - k) * mean + k * rv.mean().item(), max(0.05, (1 - k) * std + k * rv.std().item())
        av = adv.flatten()[valid]
        advn = (adv.flatten() - av.mean()) / (av.std() + 1e-6)
        target = (ret.flatten() - mean) / std
        fobs, fw, fa, flp = B["obs"].flatten(0, 3), B["w"].flatten(0, 2), B["a"].flatten(), B["lp"].flatten()
        stats = []
        for _ in range(cfg["epochs"]):
            for j in valid[torch.randperm(len(valid), device=dev)].split(cfg["minibatch"]):
                if len(j) < cfg["minibatch"] // 2:
                    continue
                with torch.autocast(dev.type, torch.float16, enabled=amp):
                    logits, v = model(fobs[j].float() / 255, fw[j // N])
                dist = torch.distributions.Categorical(logits=logits.float())
                logr = dist.log_prob(fa[j]) - flp[j]
                ratio = logr.exp()
                pg = -torch.min(ratio * advn[j], ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * advn[j]).mean()
                vl = F.smooth_l1_loss(v.float(), target[j])
                ent = dist.entropy().mean()
                opt.zero_grad(set_to_none=True)
                policy = 0.0 if sp.it <= warmup else 1.0
                scaler.scale(policy * (pg - ent_coef * ent) + 0.5 * vl).backward()
                if policy == 0.0:               # warm-up: the critic's loss must not move the saved actor
                    for prm in model.actor.parameters():
                        prm.grad = None
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(opt)
                scaler.update()
                stats.append(torch.stack([ent, vl, ((ratio - 1) - logr).mean()]).detach())
        ent, vl, kl = torch.stack(stats).mean(0).tolist() if stats else (0, 0, 0)
        sp.finish(model.actor, entropy=ent, value_loss=vl, kl=kl, return_std=std)
    sp.end()
    return model.actor, sp.history, (model.state_dict(), mean, std)


if __name__ == "__main__":
    main(train)
