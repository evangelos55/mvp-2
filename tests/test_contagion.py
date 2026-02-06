import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from contagion import compute_contagion_matrix


# Dummy Ricci series: 10 time steps, 17x17 symmetric matrices
T, N = 10, 17
ricci_series = np.random.uniform(-1, 0.4, size=(T, N, N))
for t in range(T):
    ricci_series[t] = (ricci_series[t] + ricci_series[t].T) / 2  # enforce symmetry

contagion = compute_contagion_matrix(ricci_series, threshold=0.1)
print("Contagion shape:", contagion.shape)
