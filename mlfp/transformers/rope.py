"""Rotary positional embeddings (RoPE)

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    x = torch.randn(2, 5, 16)    # (batch, seq, head_dim) — head_dim must be even
