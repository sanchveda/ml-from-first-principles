"""Group relative policy optimization (GRPO) objective

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    rewards = torch.tensor([[1.0, 0.0, 1.0, 0.0]])        # 1 prompt, 4 completions
    old_logp = torch.randn(1, 4, 10)                      # (prompt, completion, seq)
    new_logp = (old_logp + 0.1 * torch.randn(1, 4, 10)).requires_grad_()
    clip_eps = 0.2
