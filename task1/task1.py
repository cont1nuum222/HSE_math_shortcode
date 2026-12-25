import matplotlib.pyplot as plt
import numpy as np

x, q = [1, 2, 2, 4, 5], 0.6
values, counts = np.unique(x, return_counts=True)
pad = 0.1 * np.ptp(values) or 1
plt.step(np.r_[values[0] - pad, values, values[-1] + pad],
         np.r_[0, counts.cumsum() / len(x), 1], where="post")
plt.xlabel("x")
plt.ylabel("F(x)")
print("Квантиль:", np.quantile(x, q, method="inverted_cdf"))
plt.show()
