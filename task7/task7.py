import numpy as np
from scipy.stats import beta, norm


def quantile_ci(x, q, confidence=0.95, method="exact"):
    x = np.sort(x)
    if not x.size or not (0 < q < 1 and 0 < confidence < 1):
        raise ValueError("Нужна непустая выборка и вероятности строго между 0 и 1.")
    n, tail = x.size, (1 - confidence) / 2
    if method == "exact":
        # F(X_(k)) имеет закон Beta(k, n+1-k).
        k = np.arange(1, n + 1)
        law = beta(k, n + 1 - k)
        left = np.count_nonzero(law.isf(tail) <= q)
        # Если ниже квантили k наблюдений, верхний ранг — k+1.
        right = 1 + np.count_nonzero(law.ppf(tail) < q)
    elif method == "normal":
        delta = norm.isf(tail) * np.sqrt(n * q * (1 - q))
        left = max(0, int(np.floor(n * q - delta)))
        right = min(n + 1, int(np.ceil(n * q + delta)) + 1)
    else:
        raise ValueError("Метод: exact или normal.")
    # Ранги 0 и n+1 означают, что конечной границы нет.
    return np.r_[-np.inf, x, np.inf][[left, right]]


if __name__ == "__main__":
    for method in ("normal", "exact"):
        print(method, quantile_ci(np.arange(1, 21), 0.5, method=method))
