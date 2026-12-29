"""PyTorch training and evaluation loop

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    X = torch.randn(500, 2)
    y = (X[:, 0] * X[:, 1] > 0).long()            # XOR pattern
    X_train, y_train = X[:400], y[:400]
    X_val, y_val = X[400:], y[400:]
