"""Contrastive loss (InfoNCE)

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    z1 = torch.randn(8, 16)                 # 8 samples
    z2 = z1 + 0.1 * torch.randn(8, 16)      # z2[i] is the positive pair of z1[i]
