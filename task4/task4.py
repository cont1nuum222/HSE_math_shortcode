import numpy as np
from scipy.special import poch
from scipy.stats import kurtosis, skew

x = np.array([1, 2, 2, 4, 5])
print("Среднее, медиана:", x.mean(), np.median(x))
n = x.size
print("Смещённые дисперсия и СКО:", x.var(), x.std())
print("Несмещённая дисперсия:", x.var(ddof=1))
# Для нормальной выборки E[s] = c4 * sigma.
c4 = np.sqrt(2 / (n - 1)) * poch((n - 1) / 2, 0.5)
print("Несмещённое СКО при нормальности:", x.std(ddof=1) / c4)
print("Асимметрия, эксцесс:", skew(x, bias=False), kurtosis(x, bias=False))
