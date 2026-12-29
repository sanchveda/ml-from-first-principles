"""Numerically stable softmax

Stack: NumPy

softmax(z)_j = exp(z_j) / sum_k exp(z_k)

exp(1000) overflows to inf, so a naive softmax returns nan for large logits.
Softmax doesn't change if you subtract the same constant from every logit in a row,
so subtract the row max first: the largest exponent becomes exp(0) = 1.
"""

import numpy as np


def naive_softmax(Z):
    # Z (n, k) -> P (n, k), straight from the formula (this one is allowed to break)
    return np.exp(Z) / np.sum(np.exp(Z), axis=1, keepdims=True)
    


def softmax(Z):
    # Z (n, k) -> P (n, k), each row sums to 1, no overflow for large logits
    # subtract each row's max (keepdims=True so the shapes broadcast)
    Z_hat = Z - np.max(Z, axis =1 , keepdims=True)
    return np.exp(Z_hat) / np.sum(np.exp(Z_hat), axis = 1, keepdims=True)



def log_softmax(Z):
    # Z (n, k) -> log P (n, k), computed WITHOUT taking np.log(softmax(Z))
    # (that gives -inf when a probability underflows to 0)
    # hint: log softmax(z)_j = z_j - logsumexp(z), and logsumexp(z) = m + log(sum exp(z - m)), m = max(z)
    # TODO
    pass


if __name__ == "__main__":
    logits = np.array([[1.0, 2.0, 3.0],
                       [1000.0, 1001.0, 1002.0]])   # 2nd row breaks a naive softmax

    # ---------------- Naive vs. stable ----------------
    with np.errstate(over="ignore", invalid="ignore"):
        print("Naive softmax:\n", naive_softmax(logits))
    P = softmax(logits)
    print("Stable softmax:\n", P.round(4))
    print("(both rows should be [0.09 0.2447 0.6652]: shifting the logits doesn't change softmax)")

    # ---------------- Sanity checks ----------------
    print("\nRow sums:", P.sum(axis=1), "(expect [1. 1.])")
    print("Matches row 1 naive:", np.allclose(P[0], naive_softmax(logits[:1])[0]))
    print("Invariant to a shift:", np.allclose(softmax(logits), softmax(logits - 500)))

    # ---------------- log-softmax ----------------
    extreme = np.array([[0.0, -1000.0]])            # P[0, 1] underflows to 0
    with np.errstate(divide="ignore"):
        print("\nlog(softmax(extreme)):", np.log(softmax(extreme)), "(the -inf is the problem)")
    print("log_softmax(extreme):  ", log_softmax(extreme), "(expect [0. -1000.])")
    print("log_softmax matches log(softmax) on normal logits:",
          np.allclose(log_softmax(logits), np.log(softmax(logits))))
