import numpy as np

class LinearRegressionScratch:
    def __init__(self, lr=0.01, n_iters=3000):
        self.lr = lr
        self.n_iters = n_iters

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.W = np.zeros(n_features)
        self.b = 0

        for _ in range(self.n_iters):
            y_pred = X @ self.W + self.b

            dw = (1/n_samples) * X.T @ (y_pred - y)
            db = (1/n_samples) * np.sum(y_pred - y)

            self.W -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, X):
        return X @ self.W + self.b

