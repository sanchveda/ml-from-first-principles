"""Proximal policy optimization (PPO) objective

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    old_logp = torch.randn(4, 10)                          # (batch, seq)
    new_logp = (old_logp + 0.1 * torch.randn(4, 10)).requires_grad_()
    advantages = torch.randn(4, 10)
    clip_eps = 0.2
