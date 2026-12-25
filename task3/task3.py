import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


def mle(pdf, x, p0, bounds=None):
    def loss(p):
        values = np.array([pdf(t, p) for t in x])
        if np.any(~np.isfinite(values) | (values <= 0)):
            return np.inf
        return -np.log(values).sum()

    result = minimize(loss, p0, method="Nelder-Mead", bounds=bounds)
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(result.message)
    return result.x


if __name__ == "__main__":
    def pdf(t, p):
        return norm.pdf(t, loc=p[0], scale=p[1])

    print(mle(pdf, [1, 2, 2, 4, 5], [2, 1], [(None, None), (1e-8, None)]))
