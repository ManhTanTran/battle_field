"""QMIX trên cùng quy trình PQN và self-play với VDN.

Sao chép vòng lặp train từ vdn.py để giữ nguyên bản đối chứng. Dùng lại QNet,
CFG và CLI của VDN. Khác biệt khi học là mixer, lambda-return cấp đội và
tối ưu thêm tham số mixer. Mixer tiếp tục từ Easy sang Hard cùng QNet,
nhưng chỉ QNet được dùng cho self-play và xuất TorchScript.

mixer="sum" dùng mục tiêu gốc của VDN (tổng các lambda-return từng agent).
Với tử vong giữa trận, mục tiêu đó khác lambda-return dừng theo cả trận của QMIX.
"""
import torch
import torch.nn as nn

from bzrl.env.par_env import N
from bzrl.methods.selfplay import SelfPlay, main
from bzrl.methods.vdn import CFG as VDN_CFG, QNet

CFG = {**VDN_CFG, "mixer_embed": 32, "hyper_hidden": 64}


class Mixer(nn.Module):
    """QMIX (Rashid et al., 2018), đơn điệu theo Q của từng agent đang học."""

    def __init__(self, embed=32, hyper_hidden=64):
        super().__init__()
        self.w1 = nn.Linear(487, N * embed)
        self.b1 = nn.Linear(487, embed)
        self.w2 = nn.Linear(487, embed)
        self.b2 = nn.Sequential(nn.Linear(487, hyper_hidden), nn.ReLU(), nn.Linear(hyper_hidden, 1))

    def forward(self, q, world, mask):
        q = q.masked_fill(~mask, 0)
        w1 = self.w1(world).abs().unflatten(-1, (N, -1))
        hidden = nn.functional.elu((q.unsqueeze(-2) @ w1).squeeze(-2) + self.b1(world))
        return (hidden * self.w2(world).abs()).sum(-1) + self.b2(world).squeeze(-1)


def lambda_returns(reward, done, values, bootstrap, gamma, lam):
    returns = torch.empty_like(reward)
    g = best = bootstrap
    for t in reversed(range(len(reward))):
        g = returns[t] = reward[t] + gamma * (1 - done[t]) * ((1 - lam) * best + lam * g)
        best = values[t]
    return returns


@torch.no_grad()
def team_returns(mixer, batch, best, world, mask, gamma, lam):
    values = mixer(batch["best"], batch["w"], batch["m"]).masked_fill(~batch["m"].any(-1), 0)
    bootstrap = mixer(best, world, mask).masked_fill(~mask.any(-1), 0)
    rewards = batch["r"].masked_fill(~batch["m"], 0).sum(-1)
    done = batch["finished"].unsqueeze(-1).float()
    return lambda_returns(rewards, done, values, bootstrap, gamma, lam)


def losses(chosen, own_target, team, agent, mask, world, mixer, team_target, team_power):
    error = chosen - own_target
    size = torch.zeros(len(mask), device=chosen.device).index_add_(0, team, torch.ones_like(error))
    if mixer is None:
        team_error = torch.zeros_like(size).index_add_(0, team, error)
    else:
        slots = chosen.new_zeros(mask.shape).index_put((team, agent), chosen)
        team_error = mixer(slots, world, mask) - team_target
    return (team_error.square() / size ** team_power).mean(), error.square().mean()


def train(setting, minutes, seed=0, deadline=None, snapshot=None, log_every=30, state=None, **changes):
    """``changes`` override CFG. ``deadline``: time.monotonic() limit shared by several trainings.
    ``state``: what an earlier training returned, to continue that model."""
    cfg = {**CFG, **changes}
    mixer_name = cfg.get("mixer", "qmix")
    if mixer_name not in ("qmix", "sum"):
        raise ValueError(f"Mixer không hợp lệ: {mixer_name}")
    sp = SelfPlay(setting, minutes, seed, cfg, deadline, snapshot, log_every)
    dev, n, T = sp.dev, sp.n, cfg["rollout"]
    amp = dev.type == "cuda"
    net = QNet(cfg["temperature"]).to(dev)
    if state:                                   # it already plays: no new phase of random actions
        net.load_state_dict(state["net"])
        cfg["epsilon"] = (cfg["epsilon"][1],) * 2
    mixer = None
    if mixer_name == "qmix":
        # Giữ luồng RNG lấy mẫu hành động giống VDN lúc bắt đầu mỗi stage.
        with torch.random.fork_rng(devices=[]):
            mixer = Mixer(cfg["mixer_embed"], cfg["hyper_hidden"]).to(dev)
        if state and state["mixer"] is not None:
            mixer.load_state_dict(state["mixer"])
    parameters = list(net.parameters()) + (list(mixer.parameters()) if mixer is not None else [])
    opt = torch.optim.Adam(parameters, cfg["lr"], eps=1e-5)
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    shape = (n, 2, N)
    B = {k: torch.zeros((T, *shape), device=dev) for k in ("best", "r", "d")}
    B["obs"] = torch.zeros((T, *shape, 13, 13, 7), dtype=torch.uint8, device=dev)
    B["a"] = torch.zeros((T, *shape), dtype=torch.long, device=dev)
    B["m"] = torch.zeros((T, *shape), dtype=torch.bool, device=dev)
    B["finished"] = torch.zeros((T, n), dtype=torch.bool, device=dev)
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
            B["finished"][t] = sp.finished
            if munchausen:
                B["r"][t].view(-1)[idx] += munchausen * (tau * logp.gather(1, a[:, None]).squeeze(1)).clamp(min=-1)

        *_, best = run()
        ret = lambda_returns(B["r"], B["d"], B["best"], best, cfg["gamma"], cfg["lam"])
        targets = None
        if mixer is not None:
            targets = team_returns(mixer, B, best, sp.world * cfg["central"], sp.learner,
                                   cfg["gamma"], cfg["lam"]).flatten()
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
                chosen = q.gather(1, fa[j[team], agent][:, None]).squeeze(1)
                team_loss, own = losses(chosen, fr[j[team], agent], team, agent, fm[j], fw[j],
                                        mixer, targets[j] if targets is not None else None, cfg["team_power"])
                opt.zero_grad(set_to_none=True)
                scaler.scale(team_loss + cfg["own_loss"] * own).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(parameters, 10.0)
                scaler.step(opt)
                scaler.update()
                stats.append(torch.stack([team_loss, own, q.max(1).values.mean(), (q.max(1).values - q.mean(1)).mean()]).detach())
        team_loss, own, qmax, gap = torch.stack(stats).mean(0).tolist() if stats else (0, 0, 0, 0)
        loss_name = "qmix_loss" if mixer is not None else "vdn_loss"
        sp.finish(net, eps=eps, own_loss=own, q_max=qmax, q_gap=gap, **{loss_name: team_loss})
    sp.end()
    return net, sp.history, dict(net=net.state_dict(), mixer=mixer.state_dict() if mixer is not None else None)


if __name__ == "__main__":
    main(train)
