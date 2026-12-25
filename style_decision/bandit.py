"""Contextual Bandits (LinUCB and Thompson Sampling) for Cold-Start fashion exploration."""

from __future__ import annotations

import numpy as np


class LinUCBBandit:
    """Disjoint-free shared linear UCB bandit over compact item-user context vectors."""

    def __init__(self, dim: int, *, alpha: float = 0.35, reg_lambda: float = 1.0) -> None:
        self.dim = dim
        self.alpha = alpha
        self.a_mat = np.eye(dim, dtype=np.float64) * reg_lambda
        self.a_inv = np.eye(dim, dtype=np.float64) / reg_lambda
        self.b_vec = np.zeros(dim, dtype=np.float64)

    def score_and_bonus(self, x: np.ndarray) -> tuple[float, float]:
        x = np.asarray(x, dtype=np.float64)
        theta = self.a_inv @ self.b_vec
        mean = float(np.dot(theta, x))
        var = max(0.0, float(x @ self.a_inv @ x))
        bonus = self.alpha * float(np.sqrt(var))
        return mean, bonus

    def update(self, x: np.ndarray, reward: float) -> None:
        x = np.asarray(x, dtype=np.float64)
        self.a_mat += np.outer(x, x)
        self.b_vec += float(reward) * x
        # Sherman-Morrison O(d^2) rank-1 inverse update
        ax = self.a_inv @ x
        denom = 1.0 + float(np.dot(x, ax))
        self.a_inv -= np.outer(ax, ax) / denom


class ThompsonSamplingBandit:
    """Linear Gaussian Thompson Sampling bandit for stochastic Cold-Start exploration."""

    def __init__(self, dim: int, *, v_scale: float = 0.25, reg_lambda: float = 1.0, seed: int = 42) -> None:
        self.dim = dim
        self.v_scale = v_scale
        self.a_inv = np.eye(dim, dtype=np.float64) / reg_lambda
        self.b_vec = np.zeros(dim, dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    def sample_score(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64)
        mean_theta = self.a_inv @ self.b_vec
        cov = (self.v_scale ** 2) * self.a_inv
        cov = 0.5 * (cov + cov.T) + 1e-8 * np.eye(self.dim)
        sampled_theta = self.rng.multivariate_normal(mean_theta, cov)
        return float(np.dot(sampled_theta, x))

    def update(self, x: np.ndarray, reward: float) -> None:
        x = np.asarray(x, dtype=np.float64)
        self.b_vec += float(reward) * x
        ax = self.a_inv @ x
        denom = 1.0 + float(np.dot(x, ax))
        self.a_inv -= np.outer(ax, ax) / denom
