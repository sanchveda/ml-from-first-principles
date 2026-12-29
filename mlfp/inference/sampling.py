"""Top-k and top-p sampling

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    logits = torch.randn(1, 20)    # (batch, vocab)
    k, p = 5, 0.9
