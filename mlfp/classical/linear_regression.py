"""Linear regression — analytical solution and gradient descent

Stack: NumPy
"""

import numpy as np
import pdb 
class LinearRegression:
    def __init__(self, dim):
        self.W = np.random.rand(dim,1)
        self.B = np.random.rand()
        self.dW = np.zeros((dim,1))
        self.dB = 0
    
    def forward(self, x):
        Y = x @ self.W + self.B
        return Y 
        
    def backward(self, X, Y, Y_hat):
        self.dW = X.T @ (Y_hat - Y) * (2/Y.shape[0])
        self.dB = np.sum((Y_hat - Y)) * (2/Y.shape[0])
            
    def loss(self, Y_hat, Y):
        return np.sum((Y_hat - Y) ** 2) / Y.shape[0]
    
    def step(self, lr):
        self.W = self.W - lr * self.dW
        self.B = self.B - lr * self.dB

if __name__ == "__main__":
    dim = 4
    # 6 samples, 4 features
    X = np.array([[1, 2, 0, 1],
                  [2, 0, 1, 3],
                  [0, 1, 2, 1],
                  [3, 1, 1, 0],
                  [1, 3, 2, 2],
                  [2, 2, 0, 1],
                  ]).astype(float)

    # labels: Y = X @ [2, -1, 0.5, 3] + 1
    Y = np.array([[4.0],
                  [14.5],
                  [4.0],
                  [6.5],
                  [7.0],
                  [6.0],
                  ])
    
    # ---------------- Training ----------------
    epochs = 2000
    lr = 0.05            # diverges above ~0.115 for this data
    np.random.seed(0)    # same starting weights every run

    model = LinearRegression(dim)
    losses = []

    for epoch in range(epochs):
        output = model.forward(X)            # 1. predict
        loss = model.loss(output, Y)         # 2. measure
        model.backward(X, Y, output)         # 3. gradients
        model.step(lr)                       # 4. update

        losses.append(loss)
        if epoch % 200 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:4d} | loss {loss:.6f}")

    print("\nLearned W:", model.W.ravel().round(4), "| B:", round(float(model.B), 4))
    print("True    W: [ 2.  -1.   0.5  3. ] | B: 1.0")

    # ---------------- Test ----------------
    # New samples the model never saw. Labels use the same rule: X @ [2, -1, 0.5, 3] + 1
    X_test = np.array([[1, 1, 1, 1],
                       [0, 0, 0, 0],
                       [2, 1, 0, 3],
                       [1, 0, 2, 0],
                       ]).astype(float)
    Y_test = np.array([[5.5],
                       [1.0],
                       [13.0],
                       [4.0],
                       ])

    Y_pred = model.forward(X_test)
    print("\nTest predictions vs. truth:")
    for pred, true in zip(Y_pred.ravel(), Y_test.ravel()):
        print(f"  predicted {pred:8.4f} | true {true:5.1f}")
    print("Test loss:", model.loss(Y_pred, Y_test))
