"""Causal and padding masks

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    q = torch.randn(2, 5, 8)     # (batch, seq, d_k)
    k = torch.randn(2, 5, 8)
    v = torch.randn(2, 5, 8)
    lengths = torch.tensor([5, 3])   # real tokens per sequence, the rest is padding
