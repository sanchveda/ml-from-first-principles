"""Grouped-query attention (GQA)

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    x = torch.randn(2, 5, 32)    # (batch, seq, d_model)
    n_heads = 8
    n_kv_heads = 2
