"""Детекторы аномалий. У всех единый интерфейс: fit(X_normal) и score(X),
где больший score = более аномальная запись."""
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor


class PCADetector:
    """Baseline: ошибка реконструкции в пространстве главных компонент."""
    name = "PCA (baseline)"

    def __init__(self, variance=0.90):
        self.variance = variance

    def fit(self, X):
        self.pca_ = PCA(n_components=self.variance, random_state=0).fit(X)
        return self

    def feature_errors(self, X):
        R = self.pca_.inverse_transform(self.pca_.transform(X))
        return (X - R) ** 2

    def score(self, X):
        return self.feature_errors(X).mean(axis=1)


class IForestDetector:
    """Isolation Forest: аномалии изолируются меньшим числом случайных разбиений."""
    name = "Isolation Forest"

    def __init__(self, n_estimators=300, max_samples=512, max_features=1.0, seed=42):
        self.params = dict(n_estimators=n_estimators, max_samples=max_samples,
                           max_features=max_features, random_state=seed, n_jobs=-1)

    def fit(self, X):
        self.model_ = IsolationForest(**self.params).fit(X)
        return self

    def score(self, X):
        return -self.model_.score_samples(X)


class AutoencoderDetector:
    """Полносвязный автоэнкодер (вход → 32 → 12 → 32 → выход).
    Учится восстанавливать нормальный трафик; на атаках ошибка выше."""
    name = "Autoencoder"

    def __init__(self, hidden=(32, 12, 32), alpha=1e-4, max_iter=200, seed=42):
        self.model_ = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", alpha=alpha,
                                   batch_size=256, learning_rate_init=1e-3, max_iter=max_iter,
                                   early_stopping=True, n_iter_no_change=10, random_state=seed)

    def fit(self, X):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.model_.fit(X, X)
        return self

    def feature_errors(self, X):
        return (X - self.model_.predict(X)) ** 2

    def score(self, X):
        return self.feature_errors(X).mean(axis=1)


def threshold_from_normal(scores_normal, fpr_target=0.05):
    """Порог без меток атак: квантиль оценок на отложенном нормальном трафике.
    fpr_target — допустимая доля ложных тревог (бюджет SOC)."""
    return float(np.quantile(scores_normal, 1 - fpr_target))
