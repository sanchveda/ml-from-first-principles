"""Adam optimizer

Stack: NumPy / PyTorch
"""

import numpy as np
import torch


# TODO: implement


if __name__ == "__main__":
    X = np.random.randn(100, 3)
    true_w = np.array([[2.0], [-1.0], [0.5]])
    y = X @ true_w + 0.1 * np.random.randn(100, 1)   # fit w with your Adam
