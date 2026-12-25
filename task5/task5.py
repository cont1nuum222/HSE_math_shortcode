import numpy as np


def bootci(est, x, confidence=0.95, n_resamples=10_000, seed=None):
    rng = np.random.default_rng(seed)
    estimates = [est(rng.choice(x, len(x), replace=True)) for _ in range(n_resamples)]
    tail = (1 - confidence) / 2
    return np.quantile(estimates, [tail, 1 - tail])


if __name__ == "__main__":
    print(bootci(np.mean, [1, 2, 2, 4, 5], seed=42))
