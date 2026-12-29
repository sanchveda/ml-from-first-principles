"""Loss functions and their gradients

Stack: NumPy

A loss turns predictions and targets into a single number, and its gradient is
where backprop starts:

    forward(pred, target) -> L, a single number
    grad(pred, target)    -> dL/dpred, same shape as pred

Averages: the regression losses, hinge and BCE average over all elements;
cross-entropy and KL sum over the classes and average over the n rows.
The 1/n belongs in grad too.

Softmax is not a loss, but it lives here because cross-entropy and KL take
logits and apply it internally.

Fill in every TODO, then run this file: each one is checked separately.
"""

import numpy as np


# ======================= Softmax (helpers for the losses below) =======================

def softmax(Z):
    # Z (n, k) -> P (n, k), each row sums to 1. Must not overflow (softmax.py)
    # TODO
    pass


def log_softmax(Z):
    # Z (n, k) -> log P (n, k), without ever computing log(0)
    # TODO
    pass


# ======================= Regression =======================

class MSE:
    def forward(self, pred, target):
        # mean of (pred - target)^2
        # TODO
        pass

    def grad(self, pred, target):
        # don't forget the average: divide by pred.size
        # TODO
        pass


class MAE:
    def forward(self, pred, target):
        # mean of |pred - target|, less sensitive to outliers than MSE. Why?
        # TODO
        pass

    def grad(self, pred, target):
        # use 0 where pred == target
        # TODO
        pass


class Huber:
    def __init__(self, delta=1.0):
        self.delta = delta

    def forward(self, pred, target):
        # with d = pred - target:
        #   0.5 * d^2                      if |d| <= delta   (like MSE)
        #   delta * (|d| - 0.5 * delta)    otherwise         (like MAE)
        # TODO
        pass

    def grad(self, pred, target):
        # the result is d, clipped to a range. Which one?
        # TODO
        pass


# ======================= Binary classification (Z = logits) =======================

class Hinge:
    def forward(self, Z, y):
        # mean of max(0, 1 - y * Z), labels y are -1 or +1 (SVM)
        # TODO
        pass

    def grad(self, Z, y):
        # which samples get no gradient at all?
        # TODO
        pass


class BCEWithLogits:
    def forward(self, Z, y):
        # -[y log(p) + (1 - y) log(1 - p)] averaged, p = sigmoid(Z), labels y are 0 or 1
        # simplify it to use Z directly (np.logaddexp), so there is no log(0) and no clipping
        # TODO
        pass

    def grad(self, Z, y):
        # the sigmoid and the log cancel nicely: same form as dW in logistic_regression.py
        # TODO
        pass


# ======================= Multi-class classification (Z = logits) =======================

class CrossEntropy:
    def forward(self, Z, y):
        # Z (n, k), y (n,) integer labels -> mean of -log P[i, y[i]]
        # use log_softmax, not np.log(softmax(Z))
        # TODO
        pass

    def grad(self, Z, y):
        # (P - one_hot(y)) / n
        # TODO
        pass


class KLDivergence:
    def forward(self, Z, Q):
        # KL(Q || P) with P = softmax(Z); Q (n, k) holds target probabilities, all > 0
        # sum of Q * (log Q - log P) over classes, averaged over rows (used in distillation)
        # TODO
        pass

    def grad(self, Z, Q):
        # compare with cross-entropy: what replaced one_hot(y)?
        # TODO
        pass


# ======================= Checks (nothing to do below) =======================

PRED = np.array([[0.5, -1.0, 2.0], [3.0, 0.2, -2.5]])
REAL = np.array([[0.0, 1.0, 1.8], [0.5, 0.1, -2.0]])          # regression targets
SIGNS = np.array([[1.0, 1.0, -1.0], [1.0, -1.0, -1.0]])       # hinge labels
BITS = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])           # binary labels
CLASSES = np.array([2, 1])
PROBS = np.array([[0.2, 0.3, 0.5], [0.7, 0.2, 0.1]])
HUGE = np.array([[1000.0, 0.0, -1000.0]])

# loss: (target, expected value, (target, expected value) for the logits HUGE)
CASES = {
    MSE: (REAL, 1.80000000, None),
    MAE: (REAL, 0.96666667, None),
    Huber: (REAL, 0.62916667, None),
    Hinge: (SIGNS, 1.11666667, None),
    BCEWithLogits: (BITS, 0.80664711, (np.array([[0.0, 1.0, 1.0]]), (2000 + np.log(2)) / 3)),
    CrossEntropy: (CLASSES, 1.55209461, (np.array([2]), 2000.0)),
    KLDivergence: (PROBS, 0.39135883, None),
}


def check_softmax():
    P = softmax(np.array([[0.0, np.log(3.0)], [1000.0, -1000.0]]))
    if P is None:
        return "TODO"
    return "PASS" if np.allclose(P, [[0.25, 0.75], [1.0, 0.0]]) else "FAIL (wrong values)"


def check_log_softmax():
    Y = log_softmax(np.array([[0.0, np.log(3.0)], [1000.0, -1000.0]]))
    if Y is None:
        return "TODO"
    return "PASS" if np.allclose(Y, [[np.log(0.25), np.log(0.75)], [0.0, -2000.0]]) else "FAIL (wrong values)"


def check_forward(cls):
    target, expected, huge = CASES[cls]
    L = cls().forward(PRED.copy(), target)
    if L is None:
        return "TODO"
    if np.ndim(L) != 0:
        return "FAIL (should be a single number)"
    if not np.isclose(L, expected, rtol=0, atol=1e-7):
        return f"FAIL (got {L:.6f}, expected {expected:.6f})"
    if huge and not np.isclose(cls().forward(HUGE.copy(), huge[0]), huge[1]):
        return "FAIL (wrong for logits of +-1000)"
    return "PASS"


def check_grad(cls, eps=1e-5):
    target, _, huge = CASES[cls]
    G = cls().grad(PRED.copy(), target)
    if G is None:
        return "TODO"
    if run(check_forward, cls) != "PASS":
        return "waiting for forward"
    numeric = np.zeros_like(PRED)
    for idx in np.ndindex(PRED.shape):
        D = np.zeros_like(PRED)
        D[idx] = eps
        numeric[idx] = (cls().forward(PRED + D, target) - cls().forward(PRED - D, target)) / (2 * eps)
    if np.shape(G) != PRED.shape or not np.allclose(G, numeric, rtol=0, atol=1e-7):
        return "FAIL (does not match finite differences)"
    if huge and not np.all(np.isfinite(cls().grad(HUGE.copy(), huge[0]))):
        return "FAIL (not finite for logits of +-1000)"
    return "PASS"


def run(check, *args):
    # warnings are silenced: what counts is whether the result is correct and finite
    try:
        with np.errstate(all="ignore"):
            return check(*args)
    except Exception as e:
        return f"FAIL ({type(e).__name__}: {e})"


if __name__ == "__main__":
    results = [run(check_softmax), run(check_log_softmax)]
    print(f"  {'softmax':14s} | {results[0]}")
    print(f"  {'log_softmax':14s} | {results[1]}")
    for cls in CASES:
        forward, grad = run(check_forward, cls), run(check_grad, cls)
        results += [forward, grad]
        print(f"  {cls.__name__:14s} | forward: {forward} | grad: {grad}")
    print(f"\n{results.count('PASS')} / {len(results)} passed")
