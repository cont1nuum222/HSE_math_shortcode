import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

x = [1, 2, 2, 4, 5]
density = gaussian_kde(x)
pad = 3 * np.sqrt(density.covariance[0, 0])
grid = np.linspace(min(x) - pad, max(x) + pad, 300)
plt.plot(grid, density(grid))
plt.xlabel("x")
plt.ylabel("Оценка плотности")
plt.show()
