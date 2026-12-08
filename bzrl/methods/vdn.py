"""VDN with self-play, trained the PQN way: no replay buffer and no target network.

    python -m bzrl.methods.vdn hard 30 out.pt [seed] [key=value of CFG ...]
    python -m bzrl.methods.vdn easy,hard 20,30 easy.pt,hard.pt [seed]           continue the Easy model on Hard

Q_tot of a team is the sum of the Q-values of its living agents, and the team reward is the sum of their
rewards. The lambda-return of Q_tot is then the sum of the agents' own lambda-returns, so the VDN error of a
team is the sum of its agents' errors. With 81 agents that shared signal is very noisy, so each agent's own
error is added as a second loss (``own_loss``; 0 gives plain VDN).

Q = V(observation, whole map) + advantage(observation, action). The map is only used in training: V does not depend
on the action, so the exported policy needs the advantages alone.
"""
import torch
import torch.nn as nn

from bzrl.env.par_env import N
from bzrl.methods.selfplay import SelfPlay, main

CFG = dict(
    n_envs=64, rollout=32, gamma=0.985, lam=0.95, lr=5e-4, epochs=2, minibatch=256,       # minibatch counts teams
    own_loss=1.0,
    soft=True,                        # act by sampling softmax(Q / temperature) and bootstrap from its mean; False: greedy and max
    temperature=0.1,                  # the official evaluation samples from logits, so the exported logits are Q / temperature
    central=True,                     # let V see the whole map
    munchausen=0.9,                   # share of temperature * log pi(a) added to the reward: the policy then changes gradually
    team_power=2,                     # the squared team error is divided by (living agents) ** team_power
    epsilon=(1.0, 0.05), explore_fraction=0.15,        # random actions: start, end, share of the time to get there
    approach=0.3, past_fraction=0.25,                  # as in MAPPO
    resume_lr=(0.3, 0.1),             # continuing a trained model: share of lr at the start and at the end
    reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
)


class QNet(nn.Module):
    """Local observation (N, 13, 13, 7) -> Q-values (N, 21). Called directly, it returns logits."""

    def __init__(self, temperature, hidden=256):
        super().__init__()
        self.temperature = temperature
        self.conv = nn.Sequential(nn.Conv2d(7, 32, 3, stride=2), nn.GroupNorm(1, 32), nn.ReLU(),
                                  nn.Conv2d(32, 64, 3), nn.GroupNorm(1, 64), nn.ReLU(), nn.Flatten())
        self.fc = nn.Sequential(nn.Linear(64 * 4 * 4 + 7 * 5 * 5, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.world = nn.Sequential(nn.Linear(487, 128), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(hidden + 128, 128), nn.ReLU(), nn.Linear(128, 1))
        self.advantage = nn.Linear(hidden, 21)
        for layer in (self.value[-1], self.advantage):
            nn.init.orthogonal_(layer.weight, 0.01)
            nn.init.zeros_(layer.bias)

    def features(self, obs):
        x = obs.permute(0, 3, 1, 2).contiguous()
        return self.fc(torch.cat([self.conv(x), x[:, :, 4:9, 4:9].flatten(1)], 1))        # + exact nearby squares

    def q(self, obs, world):
        h = self.features(obs)
        a = self.advantage(h)
        return self.value(torch.cat([h, self.world(world)], 1)) + a - a.mean(1, keepdim=True)

    def forward(self, obs):
        return self.advantage(self.features(obs)) / self.temperature


def train(setting, minutes, seed=0, deadline=None, snapshot=None, log_every=30, state=None, **changes):
    """``changes`` override CFG. ``deadline``: time.monotonic() limit shared by several trainings.
    ``state``: what an earlier training returned, to continue that model."""
    cfg = {**CFG, **changes}
    sp = SelfPlay(setting, minutes, seed, cfg, deadline, snapshot, log_every)
    dev, n, T = sp.dev, sp.n, cfg["rollout"]
    amp = dev.type == "cuda"
    net = QNet(cfg["temperature"]).to(dev)
    if state:                                   # it already plays: no new phase of random actions
        net.load_state_dict(state)
        cfg["epsilon"] = (cfg["epsilon"][1],) * 2
    opt = torch.optim.Adam(net.parameters(), cfg["lr"], eps=1e-5)
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    shape = (n, 2, N)
    B = {k: torch.zeros((T, *shape), device=dev) for k in ("best", "r", "d")}
    B["obs"] = torch.zeros((T, *shape, 13, 13, 7), dtype=torch.uint8, device=dev)
    B["a"] = torch.zeros((T, *shape), dtype=torch.long, device=dev)
    B["m"] = torch.zeros((T, *shape), dtype=torch.bool, device=dev)
    B["w"] = torch.zeros((T, n, 2, 487), device=dev)
    tau, munchausen = cfg["temperature"], cfg["munchausen"]

    def run():                                  # Q-values of every agent alive, and the value of each agent slot
        idx = sp.alive.flatten().nonzero().squeeze(1)
        with torch.no_grad(), torch.autocast(dev.type, torch.float16, enabled=amp):
            q = net.q(sp.obs.flatten(0, 2)[idx].float() / 255, sp.world.flatten(0, 1)[idx // N] * cfg["central"]).float()
        logp = (q / tau).log_softmax(1)
        p = logp.exp() if cfg["soft"] else nn.functional.one_hot(q.argmax(1), 21).float()
        best = torch.zeros(n * 2 * N, device=dev)
        best[idx] = (p * (q - tau * logp if munchausen else q)).sum(1)
        return idx, p, logp, best.view(shape)

    while sp.running():
        share = cfg["resume_lr"] if state else (1.0, 0.1)
        for g in opt.param_groups:
            g["lr"] = cfg["lr"] * (share[0] + (share[1] - share[0]) * sp.frac)
        eps = max(cfg["epsilon"][1], cfg["epsilon"][0] + (cfg["epsilon"][1] - cfg["epsilon"][0]) * sp.frac / cfg["explore_fraction"])
        for t in range(T):
            idx, p, logp, best = run()
            a = torch.distributions.Categorical(probs=(1 - eps) * p + eps / 21).sample()
            act = torch.full((n * 2 * N,), 6, device=dev)
            act[idx] = a
            B["obs"][t], B["m"][t], B["best"][t], B["a"][t] = sp.obs, sp.learner, best, act.view(shape)
            B["w"][t] = sp.world * cfg["central"]
            B["r"][t], B["d"][t] = sp.step(act.view(shape))
            if munchausen:
                B["r"][t].view(-1)[idx] += munchausen * (tau * logp.gather(1, a[:, None]).squeeze(1)).clamp(min=-1)

        ret = torch.zeros_like(B["r"])
        *_, best = run()
        g = best                                # lambda-return of the next step
        for t in reversed(range(T)):
            g = ret[t] = B["r"][t] + cfg["gamma"] * (1 - B["d"][t]) * ((1 - cfg["lam"]) * best + cfg["lam"] * g)
            best = B["best"][t]
        fobs, fa, fm, fw, fr = (x.flatten(0, 2) for x in (B["obs"], B["a"], B["m"], B["w"], ret))
        teams = fm.any(1).nonzero().squeeze(1)
        stats = []
        for _ in range(cfg["epochs"]):
            for j in teams[torch.randperm(len(teams), device=dev)].split(cfg["minibatch"]):
                if len(j) < cfg["minibatch"] // 2:
                    continue
                team, agent = fm[j].nonzero(as_tuple=True)
                with torch.autocast(dev.type, torch.float16, enabled=amp):
                    q = net.q(fobs[j[team], agent].float() / 255, fw[j[team]]).float()
                error = q.gather(1, fa[j[team], agent][:, None]).squeeze(1) - fr[j[team], agent]
                size = torch.zeros(len(j), device=dev).index_add_(0, team, torch.ones_like(error))
                team_error = torch.zeros(len(j), device=dev).index_add_(0, team, error)          # Q_tot - its return
                vdn = (team_error ** 2 / size ** cfg["team_power"]).mean()
                own = (error ** 2).mean()
                opt.zero_grad(set_to_none=True)
                scaler.scale(vdn + cfg["own_loss"] * own).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                scaler.step(opt)
                scaler.update()
                stats.append(torch.stack([vdn, own, q.max(1).values.mean(), (q.max(1).values - q.mean(1)).mean()]).detach())
        vdn, own, qmax, gap = torch.stack(stats).mean(0).tolist() if stats else (0, 0, 0, 0)
        sp.finish(net, eps=eps, vdn_loss=vdn, own_loss=own, q_max=qmax, q_gap=gap)
    sp.end()
    return net, sp.history, net.state_dict()


if __name__ == "__main__":
    main(train)
