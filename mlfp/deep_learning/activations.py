"""Activation functions and their derivatives

Stack: NumPy

Same split as mlp.py. The activation only knows its own math:

    forward(Z)  -> Y = f(Z)
    grad(Z)     -> dY/dZ = f'(Z), the local derivative, same shape as Z

The chain rule belongs to the network's backward pass:

    dZ = dY * act.grad(Z)

Softmax is not here: it mixes a whole row and is paired with a loss, so it lives in
losses.py.

Fill in every TODO, then run this file: each method is checked separately.
"""

import math

import numpy as np


# ======================= Given =======================

# Constants chosen so activations keep mean 0 and variance 1 across layers
SELU_ALPHA = 1.6732632423543772
SELU_SCALE = 1.0507009873554805


def normal_cdf(Z):
    # P(N(0, 1) <= Z). NumPy has no erf, so apply math.erfc per element
    return 0.5 * np.vectorize(math.erfc, otypes=[float])(-Z / math.sqrt(2))


def normal_pdf(Z):
    return np.exp(-0.5 * Z ** 2) / math.sqrt(2 * math.pi)


# ======================= Sigmoid family =======================

class Sigmoid:
    def forward(self, Z):
        return 1 / (1 + np.exp(-Z))

    def grad(self, Z):
        return self.forward(Z) * (1 - self.forward(Z))


class Tanh:
    def forward(self, Z):
        # range (-1, 1), zero-centred (np.tanh is allowed)
        A= np.exp(-2 * np.abs(Z))
        return np.sign(Z) * (1 - A) / (1 + A)

    def grad(self, Z):
        return (1 - self.forward(Z) ** 2)


class Softsign:
    def forward(self, Z):
        # Z / (1 + |Z|)
        # TODO
        pass

    def grad(self, Z):
        # TODO
        pass


# ======================= ReLU family =======================

class ReLU:
    def forward(self, Z):
        # max(0, Z)
        return np.maximum(0,Z)

    def grad(self, Z):
        return (Z > 0).astype(Z.dtype)
        


class ReLU6:
    def forward(self, Z):
        # relu capped at 6 (MobileNet)
        # TODO
        pass

    def grad(self, Z):
        # TODO
        pass


class LeakyReLU:
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def forward(self, Z):
        return np.maximum(self.alpha * Z, Z)
       

    def grad(self, Z):
        G = np.where(Z>0, 1, self.alpha)
        return G


class ELU:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def forward(self, Z):
        # Z for Z > 0, alpha * (e^Z - 1) otherwise
        # np.where evaluates both branches, so e^Z may warn about overflow for large Z
        # TODO
        pass

    def grad(self, Z):
        # TODO
        pass


class SELU:
    def forward(self, Z):
        # SELU_SCALE * elu(Z) with alpha = SELU_ALPHA
        # TODO
        pass

    def grad(self, Z):
        # TODO
        pass


# ======================= Smooth ReLU-like =======================

class Softplus:
    def forward(self, Z):
        # log(1 + e^Z), a smooth relu. Must not overflow
        # TODO
        pass

    def grad(self, Z):
        # it is a function you have already written
        # TODO
        pass


class GELU:
    def forward(self, Z):
        # Z * normal_cdf(Z) (BERT)
        # TODO
        pass

    def grad(self, Z):
        # product rule; the derivative of normal_cdf is normal_pdf
        # TODO
        pass


class GELUTanh:
    def forward(self, Z):
        # 0.5 * Z * (1 + tanh(U)),  U = sqrt(2 / pi) * (Z + 0.044715 * Z^3)  (GPT-2)
        # TODO
        pass

    def grad(self, Z):
        # product rule, and chain rule through U
        # TODO
        pass


class SiLU:
    def forward(self, Z):
        # Z * sigmoid(Z), also called swish (used in SwiGLU, LLaMA)
        # TODO
        pass

    def grad(self, Z):
        # TODO
        pass


class Mish:
    def forward(self, Z):
        # Z * tanh(softplus(Z))
        # TODO
        pass

    def grad(self, Z):
        # TODO
        pass


# ======================= Hard (piecewise) approximations =======================

class HardSigmoid:
    def forward(self, Z):
        # Z / 6 + 0.5, clipped to [0, 1]
        # TODO
        pass

    def grad(self, Z):
        # TODO
        pass


class HardSwish:
    def forward(self, Z):
        # Z * hard_sigmoid(Z) (MobileNetV3)
        # TODO
        pass

    def grad(self, Z):
        # TODO
        pass


# ======================= Checks (nothing to do below) =======================

# forward values at these points (one row)
POINTS = np.array([[-2.0, -0.5, 0.5, 2.0, 7.0]])
EXPECTED = {
    Sigmoid: [0.11920292, 0.37754067, 0.62245933, 0.88079708, 0.99908895],
    Tanh: [-0.96402758, -0.46211716, 0.46211716, 0.96402758, 0.99999834],
    Softsign: [-0.66666667, -0.33333333, 0.33333333, 0.66666667, 0.87500000],
    ReLU: [0.00000000, 0.00000000, 0.50000000, 2.00000000, 7.00000000],
    ReLU6: [0.00000000, 0.00000000, 0.50000000, 2.00000000, 6.00000000],
    LeakyReLU: [-0.02000000, -0.00500000, 0.50000000, 2.00000000, 7.00000000],
    ELU: [-0.86466472, -0.39346934, 0.50000000, 2.00000000, 7.00000000],
    SELU: [-1.52016647, -0.69175819, 0.52535049, 2.10140197, 7.35490691],
    Softplus: [0.12692801, 0.47407698, 0.97407698, 2.12692801, 7.00091147],
    GELU: [-0.04550026, -0.15426877, 0.34573123, 1.95449974, 7.00000000],
    GELUTanh: [-0.04540231, -0.15428599, 0.34571401, 1.95459769, 7.00000000],
    SiLU: [-0.23840584, -0.18877033, 0.31122967, 1.76159416, 6.99362264],
    Mish: [-0.25250148, -0.22074377, 0.37524521, 1.94395896, 6.99998838],
    HardSigmoid: [0.16666667, 0.41666667, 0.58333333, 0.83333333, 1.00000000],
    HardSwish: [-0.33333333, -0.20833333, 0.29166667, 1.66666667, 7.00000000],
}
EXTREME = np.array([[-1000.0, 1000.0]])


def check_forward(cls):
    Y = cls().forward(POINTS)
    if Y is None:
        return "TODO"
    if np.shape(Y) != POINTS.shape or not np.allclose(Y, [EXPECTED[cls]], rtol=0, atol=1e-7):
        return "FAIL (wrong values)"
    return "PASS" if np.all(np.isfinite(cls().forward(EXTREME))) else "FAIL (not finite at +-1000)"


def check_grad(cls, eps=1e-5):
    # local derivative vs finite differences of forward
    Z = np.linspace(-8, 8, 80).reshape(5, 16)      # misses the kinks at 0, +-3 and 6
    act = cls()
    G = act.grad(Z)
    if G is None:
        return "TODO"
    if run(check_forward, cls) != "PASS":
        return "waiting for forward"
    numeric = (act.forward(Z + eps) - act.forward(Z - eps)) / (2 * eps)
    if np.shape(G) != Z.shape or not np.allclose(G, numeric, rtol=0, atol=1e-7):
        return "FAIL (does not match finite differences)"
    return "PASS" if np.all(np.isfinite(act.grad(EXTREME))) else "FAIL (not finite at +-1000)"


def run(check, cls):
    # warnings are silenced: what counts is whether the result is correct and finite
    try:
        with np.errstate(all="ignore"):
            return check(cls)
    except Exception as e:
        return f"FAIL ({type(e).__name__}: {e})"


if __name__ == "__main__":
    results = []
    for cls in EXPECTED:
        forward, grad = run(check_forward, cls), run(check_grad, cls)
        results += [forward, grad]
        print(f"  {cls.__name__:12s} | forward: {forward} | grad: {grad}")
    print(f"\n{results.count('PASS')} / {len(results)} passed")
