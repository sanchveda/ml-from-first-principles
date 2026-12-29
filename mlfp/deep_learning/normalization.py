"""LayerNorm and RMSNorm

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    x = torch.randn(2, 4, 8) * 5 + 3     # (batch, seq, dim), not normalized
