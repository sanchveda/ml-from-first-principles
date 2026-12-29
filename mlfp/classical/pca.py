"""PCA using SVD

Stack: NumPy
"""

import numpy as np


class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.mean = None                 # (dim,)            set by fit
        self.components = None           # (n_components, dim), each row a unit-length direction
        self.explained_variance = None   # (n_components,)   variance along each component

    def fit(self, X):
        # 1. center X (store self.mean)
        # 2. SVD of the centered data: np.linalg.svd(..., full_matrices=False)
        # 3. keep the top n_components directions -> self.components
        # 4. variance along each direction from the singular values -> self.explained_variance
        # TODO
        pass

    def transform(self, X):
        # X (n, dim) -> Z (n, n_components), coordinates along the components
        # remember to center with the mean learned in fit (not X's own mean)
        # TODO
        pass

    def inverse_transform(self, Z):
        # Z (n, n_components) -> X_rec (n, dim), back in the original space
        # TODO
        pass

    def explained_variance_ratio(self, X):
        # fraction of the TOTAL variance of X captured by each kept component -> (n_components,)
        # TODO
        pass


if __name__ == "__main__":
    # 10 samples, 3 features. Most of the spread is along one direction,
    # a little along a second, and almost none along the third.
    X = np.array([[2.5, 2.4, 0.5],
                  [0.5, 0.7, 0.1],
                  [2.2, 2.9, 0.4],
                  [1.9, 2.2, 0.6],
                  [3.1, 3.0, 0.5],
                  [2.3, 2.7, 0.4],
                  [2.0, 1.6, 0.3],
                  [1.0, 1.1, 0.2],
                  [1.5, 1.6, 0.3],
                  [1.1, 0.9, 0.1],
                  ])

    # ---------------- Fit ----------------
    model = PCA(n_components=2)
    model.fit(X)

    print("Mean:", model.mean)
    print("Components (rows):\n", model.components.round(4))
    print("Explained variance:", model.explained_variance.round(5))
    print("Explained variance ratio:", model.explained_variance_ratio(X).round(4))

    # Sanity check: components should be orthonormal, so C @ C.T is the identity
    print("C @ C.T:\n", (model.components @ model.components.T).round(6))

    # ---------------- Reduce and reconstruct ----------------
    print("\nReconstruction error for each number of components:")
    for k in range(1, X.shape[1] + 1):
        pca_k = PCA(n_components=k)
        pca_k.fit(X)
        X_rec = pca_k.inverse_transform(pca_k.transform(X))
        print(f"  k={k} | mse {np.mean((X - X_rec) ** 2):.6f}")

    # ---------------- Test ----------------
    X_test = np.array([[2.0, 2.0, 0.4]])
    print("\nTest point in PCA coordinates:", model.transform(X_test).round(4))
