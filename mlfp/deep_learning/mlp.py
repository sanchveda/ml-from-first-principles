"""Multilayer perceptron with manual backpropagation

Stack: NumPy

The network and the loss are kept separate, the same way PyTorch separates
nn.Module from the loss function.

Model (one hidden layer), outputs logits:

    X  (n, in_dim)
    Z1 = X @ W1 + b1          (n, hidden_dim)
    A1 = relu(Z1)             (n, hidden_dim)
    Z2 = A1 @ W2 + b2         (n, out_dim)     logits

Loss (outside the model):

    L   = cross_entropy(Z2, y)          mean over the batch
    dZ2 = cross_entropy_grad(Z2, y)     dL/dZ2, handed to model.backward

The model never sees the labels during backward: it only gets dL/dlogits.
"""

import numpy as np


# ======================= Loss functions (copy from softmax.py / cross_entropy.py) =======================

def softmax(Z):
    # Z (n, k) -> P (n, k), numerically stable (softmax.py)
    Z = Z - Z.max(axis=1, keepdims=True)         # largest logit per row becomes 0: no overflow
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def cross_entropy(Z, y):
    # Z (n, k) logits, y (n,) integer labels -> mean loss, a single number (cross_entropy.py)
    # log-softmax via logsumexp, so no log(0) even for extreme logits
    Z = Z - Z.max(axis=1, keepdims=True)
    log_P = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    n = Z.shape[0]
    return -np.mean(log_P[np.arange(n), y])     # log-probability of the true class, per row


def cross_entropy_grad(Z, y):
    # Z (n, k), y (n,) -> dL/dZ (n, k) (cross_entropy.py)
    # softmax + cross-entropy combine to (P - one_hot(y)) / n
    n = Z.shape[0]
    dZ = softmax(Z)
    dZ[np.arange(n), y] -= 1
    return dZ / n


# ======================= Model =======================

class MLP:
    def __init__(self, dimensions: list[int]):
        # weights: small random values, e.g. He init np.random.randn(...) * np.sqrt(2 / fan_in)
        # biases: zeros
        
        # Trainable parameters
        self.W = []
        self.B = []
        
        # Backward gradients
        self.dZ = []
        self.dY = []
        self.dW = []
        self.dB = []

        self.dimensions = dimensions
        self.K = len(self.dimensions) - 1
        # values saved by forward that backward needs (X, Z1, A1 ...)
        self.cache = {}
    
    def init_parameters(self):
        for i in range(1, self.K + 1):
            self.W.append(np.random.randn(self.dimensions[i-1], self.dimensions[i]))
            self.B.append(np.zeros(self.dimensions[i]))
            self.dW.append(np.zeros((self.dimensions[i-1], self.dimensions[i])))
            self.dZ.append(None)
            self.dY.append(None)
            self.dB.append(np.zeros((self.dimensions[i])))


    def relu(self, Z):
        # elementwise max(0, Z)
        return np.maximum(0, Z)

    def relu_grad(self, Z):
        # derivative of relu with respect to Z: 1 where Z > 0, else 0 (same shape as Z)
        return (Z > 0).astype(Z.dtype)

    def forward(self, X):
        # X (n, in_dim) -> logits Z2 (n, out_dim). No softmax here: that belongs to the loss.
        # save whatever backward will need in self.cache
        self.cache["Y"] = []
        self.cache["Z"] = []
        self.cache["Y"].append(X)
        for i in range(self.K):
            Z_i = X @ self.W[i] + self.B[i]
            if i < self.K - 1:
                Y_i = self.relu(Z_i)
            else:
                Y_i = Z_i
            self.cache["Z"].append(Z_i)
            self.cache["Y"].append(Y_i)

            X = Y_i
        return X

    def backward(self, dZ2):
        # dZ2 (n, out_dim) = dL/dlogits, from the loss.
         
        # Nth-layer
        self.dY[-1] = dZ2  # (n, out_dim)
        self.dZ[-1] = self.dY[-1] # since no relu (n, outdim)
        self.dW[-1] = self.cache["Y"][-2].T @ self.dZ[-1]  #(outdim_n-1, outdim_n)
        self.dB[-1] = self.dZ[-1].sum(axis=0) 
        
        
        for i in range (self.K-2, -1, -1):
            self.dY[i] = self.dZ[i+1] @ self.W[i+1].T
            self.dZ[i] = self.relu_grad(self.cache["Z"][i]) * self.dY[i]
            self.dW[i] = self.cache["Y"][i].T @ self.dZ[i]
            self.dB[i] = self.dZ[i].sum(axis=0)
        

    def step(self, lr):
        # plain gradient descent on all four parameters
        # TODO
        pass

    def predict(self, X):
        # X (n, in_dim) -> labels (n,), the class with the largest logit
        # (argmax of the logits equals argmax of the probabilities, so no softmax needed)
        # TODO
        pass


# ======================= Gradient check =======================

def gradient_check(model, X, y, eps=1e-5):
    # Compare backward's gradients with finite differences: (L(w + eps) - L(w - eps)) / (2 eps).
    # Returns the largest relative error over all parameters (should be below ~1e-6).
    Z = model.forward(X)
    model.backward(cross_entropy_grad(Z, y))
    worst = 0.0
    for name in ["W1", "b1", "W2", "b2"]:
        param = getattr(model, name)
        analytic = getattr(model, "d" + name)
        numeric = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + eps
            loss_plus = cross_entropy(model.forward(X), y)
            param[idx] = old - eps
            loss_minus = cross_entropy(model.forward(X), y)
            param[idx] = old
            numeric[idx] = (loss_plus - loss_minus) / (2 * eps)
        rel = np.max(np.abs(analytic - numeric) / np.maximum(1e-8, np.abs(analytic) + np.abs(numeric)))
        print(f"  {name:2s} | max relative error {rel:.2e}")
        worst = max(worst, rel)
    return worst


if __name__ == "__main__":
    np.random.seed(0)
    X = np.random.randn(200, 2)
    y = (X[:, 0] * X[:, 1] > 0).astype(int)      # XOR pattern: needs a hidden layer
    X_train, y_train = X[:160], y[:160]
    X_test, y_test = X[160:], y[160:]

    in_dim, hidden_dim, out_dim = 2, 16, 2

    # ---------------- Gradient check ----------------
    # Run this first: if backward is wrong, training results mean nothing.
    print("Gradient check (small model, 5 samples):")
    small = MLP(in_dim, 4, out_dim)
    worst = gradient_check(small, X_train[:5], y_train[:5])
    print("  PASS" if worst < 1e-6 else "  FAIL: backward does not match the numerical gradient")

    # ---------------- Training ----------------
    epochs = 3000
    lr = 0.5

    model = MLP(in_dim, hidden_dim, out_dim)
    losses = []

    print("\nTraining:")
    for epoch in range(epochs):
        logits = model.forward(X_train)              # 1. predict logits
        loss = cross_entropy(logits, y_train)        # 2. measure (outside the model)
        dlogits = cross_entropy_grad(logits, y_train)
        model.backward(dlogits)                      # 3. gradients, from dL/dlogits only
        model.step(lr)                               # 4. update

        losses.append(loss)
        if epoch % 300 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:4d} | loss {loss:.6f}")

    train_acc = np.mean(model.predict(X_train) == y_train)
    print("\nTrain accuracy:", train_acc, "(expect above 0.95; logistic regression gets about 0.5 here)")

    # ---------------- Test ----------------
    test_acc = np.mean(model.predict(X_test) == y_test)
    print("Test accuracy:", test_acc)

    X_corners = np.array([[ 1.0,  1.0],      # same sign -> class 1
                          [-1.0, -1.0],      # same sign -> class 1
                          [ 1.0, -1.0],      # opposite  -> class 0
                          [-1.0,  1.0],      # opposite  -> class 0
                          ])
    P_corners = softmax(model.forward(X_corners))     # probabilities only when we want to show them
    print("\nCorner points:")
    for x, p, label in zip(X_corners, P_corners, model.predict(X_corners)):
        print(f"  x {x} | P(class 1) {p[1]:.4f} | predicted {int(label)}")
