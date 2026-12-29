"""Character-level tokenizer and batching

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    text = "hello world. " * 100   # decode(encode(text)) should give text back
    batch_size, seq_len = 4, 16
