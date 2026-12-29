"""Cross-entropy loss and gradients

Stack: NumPy

For logits Z (n, k) and integer labels y (n,):

    P = softmax(Z)
    L = -(1/n) * sum_i log P[i, y[i]]

The gradient with respect to the logits is surprisingly simple: work it out by hand
with the chain rule through softmax before you code it.
"""

import numpy as np


def softmax(Z):
    # Z (n, k) -> P (n, k), numerically stable (copy your version from softmax.py)
    # TODO
    pass


def one_hot(y, k):
    # y (n,) integer labels -> Y (n, k), 1 in column y[i] of row i, 0 elsewhere
    # TODO
    pass


def cross_entropy(Z, y):
    # Z (n, k) logits, y (n,) labels -> mean loss, a single number
    # take the logs stably: use log-softmax (softmax.py), not np.log(softmax(Z))
    # pick out row i, column y[i] with fancy indexing: A[np.arange(n), y]
    # TODO
    pass


def cross_entropy_grad(Z, y):
    # Z (n, k), y (n,) -> dL/dZ (n, k)
    # the answer only needs P, the one-hot labels and n
    # TODO
    pass


def numerical_grad(f, Z, eps=1e-5):
    # finite-difference gradient of the scalar function f at Z, for checking cross_entropy_grad
    grad = np.zeros_like(Z)
    for idx in np.ndindex(Z.shape):
        old = Z[idx]
        Z[idx] = old + eps
        f_plus = f(Z)
        Z[idx] = old - eps
        f_minus = f(Z)
        Z[idx] = old
        grad[idx] = (f_plus - f_minus) / (2 * eps)
    return grad


if __name__ == "__main__":
    np.random.seed(0)
    logits = np.random.randn(4, 3)     # 4 samples, 3 classes
    y = np.array([0, 2, 1, 2])         # true class per sample

    # ---------------- Loss ----------------
    loss = cross_entropy(logits, y)
    print("Loss:", round(float(loss), 6))
    print("Uniform-guess baseline: log(3) =", round(float(np.log(3)), 6), "(random logits land in the same ballpark)")

    # ---------------- Edge cases ----------------
    confident_right = np.array([[10.0, 0.0, 0.0]])
    confident_wrong = np.array([[0.0, 10.0, 0.0]])
    print("\nConfident and right:", cross_entropy(confident_right, np.array([0])), "(expect close to 0)")
    print("Confident and wrong:", cross_entropy(confident_wrong, np.array([0])), "(expect about 10)")
    huge = np.array([[1000.0, 0.0, -1000.0]])
    print("Huge logits, wrong class:", cross_entropy(huge, np.array([2])), "(expect 2000, not inf or nan)")

    # ---------------- Gradient ----------------
    dZ = cross_entropy_grad(logits, y)
    print("\nAnalytic gradient:\n", dZ.round(4))
    print("Each row sums to 0:", np.allclose(dZ.sum(axis=1), 0))

    num = numerical_grad(lambda Z: cross_entropy(Z, y), logits.copy())
    err = np.max(np.abs(dZ - num))
    print("Max difference from numerical gradient:", f"{err:.2e}", "PASS" if err < 1e-7 else "FAIL")
