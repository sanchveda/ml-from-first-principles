"""K-means clustering

Stack: NumPy
"""

import numpy as np
import pdb 

class KMeans:
    def __init__(self, k):
        self.k = k
        self.centroids = None        # (k, dim), set by init_centroids

    def init_centroids(self, X):
        # pick k distinct samples of X as the starting centroids -> self.centroids (k, dim)
        indices = np.random.choice(np.arange(X.shape[0]),size=self.k, replace= False)
        self.centroids = X[indices]

    def assign(self, X):
        # X (n, dim) -> labels (n,), the index of the nearest centroid for each sample
        # hint: build an (n, k) matrix of squared distances, then argmin
        dist = []
        for i in range(self.k):
            dist.append(np.linalg.norm(X - self.centroids[i], axis =1))
        dist = np.array(dist)
        return np.argmin(dist, axis=0)
       
    def update(self, X, labels):
        # move each centroid to the mean of the samples assigned to it -> self.centroids (k, dim)
        # careful: what if a cluster has no samples?
        for i in range(self.k):
            if np.any(labels == i):
                self.centroids[i] = np.mean(X[labels == i],axis = 0)
            

    def inertia(self, X, labels):
        # sum of squared distances from each sample to its centroid -> a single number
        # (this is the "loss" k-means minimizes)
        inertia = 0
        for i in range(self.k):
            if np.any(labels == i):
                out = np.square(X[labels == i] - self.centroids[i])
                inertia += np.sum(out)
        return inertia

    def predict(self, X):
        # X (n, dim) -> labels (n,) using the learned centroids
        return self.assign(X)
        


if __name__ == "__main__":
    # 12 samples, 2 features, 3 clusters (around (1, 1), (5, 5) and (1, 5))
    X = np.array([[1.0, 1.0],
                  [5.0, 5.0],
                  [1.0, 5.0],
                  [1.5, 1.2],
                  [5.5, 4.8],
                  [1.3, 5.4],
                  [0.8, 1.5],
                  [4.7, 5.3],
                  [0.7, 4.8],
                  [1.2, 0.7],
                  [5.2, 5.6],
                  [1.1, 5.2],
                  ])
    k = 3

    # ---------------- Training ----------------
    max_iters = 100
    np.random.seed(0)

    model = KMeans(k)
    model.init_centroids(X)
    inertias = []

    for it in range(max_iters):
        labels = model.assign(X)             # 1. assign each sample to its nearest centroid
        old_centroids = model.centroids.copy()
        model.update(X, labels)              # 2. move centroids to the mean of their samples

        inertias.append(model.inertia(X, labels))
        print(f"iter {it:3d} | inertia {inertias[-1]:.6f}")

        if np.allclose(model.centroids, old_centroids):   # 3. stop when nothing moves
            print(f"converged after {it + 1} iterations")
            break

    print("\nLearned centroids:\n", model.centroids.round(4))
    print("True cluster means (any order):")
    print(" [1.125 1.1  ]\n [5.1   5.175]\n [1.025 5.1  ]")

    # ---------------- Test ----------------
    X_test = np.array([[0.9, 1.1],     # should join the (1, 1) cluster
                       [5.3, 5.1],     # should join the (5, 5) cluster
                       [1.2, 4.9],     # should join the (1, 5) cluster
                       ])
    print("\nTest labels:", model.predict(X_test))
    print("(label numbers are arbitrary, but the 3 test points should get 3 different labels)")
