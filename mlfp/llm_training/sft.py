"""Supervised fine-tuning (SFT)

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    pairs = [("2+3=", "5"), ("4+1=", "5"), ("6+2=", "8"), ("3+3=", "6")]   # (prompt, response)
    vocab = sorted(set("0123456789+="))
