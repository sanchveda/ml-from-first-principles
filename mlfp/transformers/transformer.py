"""Decoder-only transformer

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    text = "hello world. " * 100
    vocab = sorted(set(text))
    ids = torch.tensor([vocab.index(c) for c in text])
    x, y = ids[:-1], ids[1:]     # predict the next character
