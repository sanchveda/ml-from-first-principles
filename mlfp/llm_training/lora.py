"""Low-rank adaptation (LoRA)

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    X = torch.randn(100, 16)
    W_base = torch.randn(8, 16)                         # frozen pretrained weight
    W_delta = torch.randn(8, 2) @ torch.randn(2, 16)    # rank-2 change LoRA should learn
    Y = X @ (W_base + W_delta).T
