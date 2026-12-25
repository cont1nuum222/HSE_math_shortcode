import numpy as np
from scipy.stats import kstwo, norm, t


def mean_ci(x, confidence=0.95, method="student", bounds=None):
    x = np.asarray(x)
    n = x.size
    tail = (1 - confidence) / 2
    if method == "hora":
        a, b = bounds  # Известные границы распределения, не выборки.
        if not a <= x.min() <= x.max() <= b:
            raise ValueError("Выборка выходит за заданные границы.")
        # Точный конечновыборочный квантиль вместо приближения D_q.
        margin = (b - a) * kstwo.ppf(confidence, n)
    else:
        critical = {"normal": norm, "student": t(n - 1)}[method].isf(tail)
        margin = critical * x.std(ddof=1) / np.sqrt(n)
    return x.mean() + np.array([-margin, margin])


if __name__ == "__main__":
    for method in ("normal", "student", "hora"):
        print(method, mean_ci([1, 2, 2, 4, 5], method=method, bounds=(0, 6)))
