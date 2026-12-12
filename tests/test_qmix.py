import numpy as np
import torch

from bzrl.env.par_env import N
from bzrl.methods import qmix, vdn
from bzrl.methods.selfplay import save_actor


def test_mixer_monotone_in_every_active_slot():
    torch.manual_seed(42)
    mixer = qmix.Mixer()
    world = torch.randn(4, 487)
    values = torch.randn(4, N).requires_grad_()
    mask = torch.rand(4, N) > 0.3
    gradient, = torch.autograd.grad(mixer(values, world, mask).sum(), values)
    assert (gradient[mask] >= 0).all()
    assert (gradient[mask] > 0).any()


def test_mixer_ignores_masked_slots():
    mixer = qmix.Mixer()
    world = torch.randn(3, 487)
    values = torch.randn(3, N)
    mask = torch.rand(3, N) > 0.3
    torch.testing.assert_close(mixer(values, world, mask),
                               mixer(values.masked_fill(~mask, float("nan")), world, mask))


def test_team_return_keeps_survivors_and_stops_at_match_end():
    def sum_mixer(q, world, mask):
        return q.masked_fill(~mask, 0).sum(-1)

    mask = torch.tensor([[[[True, True], [True, False]]], [[[True, False], [False, False]]]])
    best = torch.tensor([[[[0., 0.], [0., 90.]]], [[[4., 90.], [90., 90.]]]])
    reward = torch.tensor([[[[1., -1.], [2., 90.]]], [[[2., 90.], [90., 90.]]]])
    batch = dict(m=mask, best=best, r=reward, w=torch.zeros(2, 1, 2, 487),
                 finished=torch.tensor([[False], [True]]))
    actual = qmix.team_returns(sum_mixer, batch, torch.full((1, 2, 2), 100.),
                               torch.zeros(1, 2, 487), mask[0], gamma=0.5, lam=0.5)
    torch.testing.assert_close(actual, torch.tensor([[[1.5, 2.]], [[2., 0.]]]))


def test_policy_export(tmp_path):
    from bzrl.eval.official_eval import load_policy

    path = tmp_path / "qmix.pt"
    net = qmix.QNet(temperature=0.03)
    save_actor(net, str(path))
    policy = load_policy(str(path))
    obs = np.zeros((5, 13, 13, 7), dtype=np.float32)
    assert policy.m(torch.from_numpy(obs).to(policy.device)).shape == (5, 21)
    assert policy.act(obs).shape == (5,)


class OneRollout:
    """Cùng batch cho cả hai vòng lặp, có agent chết giữa trận và có reset."""

    def __init__(self, setting, minutes, seed, cfg, deadline, snapshot, log_every):
        torch.manual_seed(seed)
        self.dev, self.n, self.frac = torch.device("cpu"), cfg["n_envs"], 0.5
        self.obs = torch.randint(0, 256, (self.n, 2, N, 13, 13, 7), dtype=torch.uint8)
        self.alive = torch.ones(self.n, 2, N, dtype=torch.bool)
        self.world = torch.randn(self.n, 2, 487)
        self.history, self.t = [], 0

    @property
    def learner(self):
        mine = self.alive.clone()
        mine[0, 1] = False
        return mine

    def running(self):
        return self.t == 0

    def step(self, act):
        self.t += 1
        reward = act.float() * 0.01
        done = torch.zeros_like(reward)
        self.finished = torch.tensor([self.t == 2])
        if self.t == 1:
            self.alive[0, 0, -1] = False
            done[0, 0, -1] = 1
        elif self.finished[0]:
            done.fill_(1)
            self.alive.fill_(True)
        return reward, done

    def finish(self, actor, **stats):
        self.history.append(stats)

    def end(self):
        pass


def test_sum_mode_matches_vdn_loss_and_update(monkeypatch):
    monkeypatch.setattr(vdn, "SelfPlay", OneRollout)
    monkeypatch.setattr(qmix, "SelfPlay", OneRollout)
    cfg = dict(seed=17, n_envs=1, rollout=3, epochs=1, minibatch=3, temperature=0.03)
    _, reference, weights = vdn.train("easy", 1, **cfg)
    _, actual, state = qmix.train("easy", 1, mixer="sum", **cfg)
    for name in ("vdn_loss", "own_loss"):
        torch.testing.assert_close(actual[0][name], reference[0][name])
    torch.testing.assert_close(state["net"], weights)
