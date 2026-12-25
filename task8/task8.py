import numpy as np
from scipy.stats import chi2


def dispersion_ci(x, confidence=0.95, method="chi2", n_resamples=10_000, seed=None):
    tail = (1 - confidence) / 2
    df = len(x) - 1
    if df < 1:
        raise ValueError("Нужны хотя бы два наблюдения.")
    if method == "chi2":
        # Точный интервал для нормальной совокупности.
        variance = df * np.var(x, ddof=1) / chi2.ppf([1 - tail, tail], df)
    elif method == "bootstrap":
        rng = np.random.default_rng(seed)
        estimates = [rng.choice(x, len(x)).var(ddof=1) for _ in range(n_resamples)]
        variance = np.quantile(estimates, [tail, 1 - tail])
    else:
        raise ValueError("Метод: chi2 или bootstrap.")
    return variance, np.sqrt(variance)


if __name__ == "__main__":
    for method in ("chi2", "bootstrap"):
        variance, std = dispersion_ci([1, 2, 2, 4, 5], method=method, seed=42)
        print(f"{method}: дисперсия {variance}, СКО {std}")
