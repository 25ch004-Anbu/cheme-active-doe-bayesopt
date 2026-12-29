"""Gaussian Process Expected Improvement loop vs random sampling."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel


def black_box_yield(x: np.ndarray) -> np.ndarray:
    """2D synthetic reactor yield surface in [0, 1]^2 (peak near 0.72, 0.35)."""
    r1 = np.exp(-12.0 * ((x[:, 0] - 0.72) ** 2 + (x[:, 1] - 0.35) ** 2))
    r2 = 0.65 * np.exp(-10.0 * ((x[:, 0] - 0.25) ** 2 + (x[:, 1] - 0.75) ** 2))
    return 100.0 * np.clip(0.1 + 0.88 * r1 + 0.88 * r2, 0.0, 0.99)


def run_bo_vs_random(budget: int = 20, n_init: int = 5, seed: int = 42) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    grid = np.array(np.meshgrid(np.linspace(0, 1, 25), np.linspace(0, 1, 25))).reshape(2, -1).T

    # BO
    x_bo = rng.uniform(0, 1, (n_init, 2))
    y_bo = black_box_yield(x_bo)
    for _ in range(budget - n_init):
        gp = GaussianProcessRegressor(kernel=1.0 * RBF(0.25) + WhiteKernel(1e-2), normalize_y=True, random_state=seed)
        gp.fit(x_bo, y_bo)
        mu, sigma = gp.predict(grid, return_std=True)
        sigma = np.maximum(sigma, 1e-6)
        imp = mu - np.max(y_bo) - 0.01
        z = imp / sigma
        ei = imp * norm.cdf(z) + sigma * norm.pdf(z)
        x_next = grid[int(np.argmax(ei)) : int(np.argmax(ei)) + 1]
        x_bo = np.vstack([x_bo, x_next])
        y_bo = np.append(y_bo, black_box_yield(x_next))

    # Random baseline
    x_rnd = rng.uniform(0, 1, (budget, 2))
    y_rnd = black_box_yield(x_rnd)
    return {
        "best_so_far_BO": np.maximum.accumulate(y_bo).tolist(),
        "best_so_far_random": np.maximum.accumulate(y_rnd).tolist(),
        "final_BO_yield": float(np.max(y_bo)),
        "final_random_yield": float(np.max(y_rnd)),
    }
