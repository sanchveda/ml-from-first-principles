"""End-to-end training: overfit one batch first, then train

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    text = "hello world. " * 100
    batch_size, seq_len = 4, 16   # on one repeated batch, the loss should drop close to 0
