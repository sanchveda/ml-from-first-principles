"""Direct preference optimization (DPO)

Stack: PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: implement


if __name__ == "__main__":
    # summed log-probs of chosen / rejected responses, batch of 4
    policy_chosen = torch.randn(4, requires_grad=True)
    policy_rejected = torch.randn(4, requires_grad=True)
    ref_chosen = torch.randn(4)
    ref_rejected = torch.randn(4)
    beta = 0.1
