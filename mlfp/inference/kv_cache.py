"""KV caching

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    vocab_size = 50
    prompt = torch.randint(0, vocab_size, (1, 5))   # (batch, seq)
