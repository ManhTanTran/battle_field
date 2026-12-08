"""Which temperature suits an exported Q-network? Plays the scripted bots with scaled logits (Hard).

    python tests/temperature.py vdn.pt [matches]        factor 2 = half the temperature = closer to greedy
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from bzrl.baselines.bots import make_bots
from bzrl.eval.measure import play
from bzrl.eval.official_eval import TorchPolicy


class Scaled(torch.nn.Module):
    def __init__(self, path, factor):
        super().__init__()
        self.net, self.factor = torch.jit.load(path), factor

    def forward(self, obs):
        return self.net(obs) * self.factor


n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
bots = {k: b for k, b in make_bots(seed=1).items() if k in ("rush", "hold3")}
for factor in (0.5, 1, 2, 4, 100):
    policy, line = TorchPolicy(Scaled(sys.argv[1], factor)), []
    for name, bot in bots.items():
        line.append(f"{name}: red {100 * play(policy, bot, 'hard', n)['win']:.0f}% blue {100 * play(bot, policy, 'hard', n)['loss']:.0f}%")
    print(f"logits x{factor:<4}", " | ".join(line), flush=True)
