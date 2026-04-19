import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

class DAGMM:
    def __init__(self, n_components=4):
        self.scaler = StandardScaler()
        self.gmm = GaussianMixture(
            n_components=n_components,
            covariance_type="full",
            reg_covar=1e-6
        )

    def fit(self, X):
        Xs = self.scaler.fit_transform(X)
        self.gmm.fit(Xs)

    def energy(self, X):
        Xs = self.scaler.transform(X)
        return -self.gmm.score_samples(Xs)