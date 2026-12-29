"""Logistic regression

Stack: NumPy
"""

import numpy as np
import pdb

class LogisticRegression:
    def __init__(self, dim):
        self.W = np.random.rand(dim, 1)
        self.B = np.random.rand()
        self.dW = np.zeros((dim, 1))
        self.dB = 0

    def sigmoid(self, z):
        # z (n, 1) -> values in (0, 1)
        return 1 / ( 1 + np.exp(-z))

    def forward(self, X):
        # X (n, dim) -> P (n, 1), the probability that each sample is class 1
        Z = X @ self.W + self.B
        return self.sigmoid(Z)
        

    def loss(self, P, Y):
        # binary cross-entropy -> a single number
        # watch out for log(0): clip P first
        P = np.clip(P, 1e-12, 1 - 1e-12)   # avoid log(0)
        return np.sum(-Y *np.log(P) - (1-Y) * np.log( 1 - P) ) * (1/Y.shape[0])
        

    def backward(self, X, Y, P):
        # set self.dW (dim, 1) and self.dB (scalar)
        # TODO: derive it with the chain rule first
        self.dW = X.T @ (P - Y) *  (1/X.shape[0])
        self.dB = np.sum(P - Y) * (1/X.shape[0])

    def step(self, lr):
        self.W = self.W - lr * self.dW
        self.B = self.B - lr * self.dB

    def predict(self, X):
        # X (n, dim) -> labels (n, 1) of 0/1, threshold the probability at 0.5
        return (self.forward(X) >= 0.5).astype(int)


if __name__ == "__main__":
    dim = 2
    # 10 samples, 2 features
    X = np.array([[0.5, 1.0],
                  [1.0, 0.5],
                  [1.5, 1.0],
                  [0.5, 2.0],
                  [1.0, 1.0],
                  [2.5, 2.0],
                  [3.0, 1.5],
                  [2.0, 3.0],
                  [3.5, 3.0],
                  [2.0, 2.5],
                  ]).astype(float)

    # labels: roughly class 1 when x1 + x2 > 3.5.
    # The last two are swapped on purpose, so the classes overlap
    # (perfectly separable data would make W grow forever).
    Y = np.array([[0],
                  [0],
                  [0],
                  [0],
                  [1],     # looks like class 0, labeled 1
                  [1],
                  [1],
                  [1],
                  [1],
                  [0],     # looks like class 1, labeled 0
                  ]).astype(float)

    # ---------------- Training ----------------
    epochs = 2000
    lr = 0.1
    np.random.seed(0)

    model = LogisticRegression(dim)
    losses = []

    for epoch in range(epochs):
        P = model.forward(X)                 # 1. predict probabilities
        loss = model.loss(P, Y)              # 2. measure
        model.backward(X, Y, P)              # 3. gradients
        model.step(lr)                       # 4. update

        losses.append(loss)
        if epoch % 200 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:4d} | loss {loss:.6f}")

    train_acc = np.mean(model.predict(X) == Y)
    print("\nLearned W:", model.W.ravel().round(4), "| B:", round(float(model.B), 4))
    print("Train accuracy:", train_acc, "(expect about 0.8: the 2 swapped labels can't both be fit by a straight line)")

    # ---------------- Test ----------------
    X_test = np.array([[0.5, 0.5],
                       [3.0, 3.0],
                       [1.0, 1.5],
                       [2.5, 2.5],
                       ]).astype(float)
    Y_test = np.array([[0],
                       [1],
                       [0],
                       [1],
                       ]).astype(float)

    P_test = model.forward(X_test)
    print("\nTest predictions vs. truth:")
    for p, label, true in zip(P_test.ravel(), model.predict(X_test).ravel(), Y_test.ravel()):
        print(f"  P(class 1) {p:.4f} | predicted {int(label)} | true {int(true)}")
    print("Test accuracy:", np.mean(model.predict(X_test) == Y_test))
