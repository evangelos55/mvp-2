import numpy as np

def compute_pc_radius_from_ricci(ricci_matrix, mode="outflow"):
    R = np.array(ricci_matrix, dtype=float)
    # Exemple simple : rayon = norme des interactions sortantes
    if mode == "outflow":
        raw = np.sum(np.abs(R), axis=1)
    elif mode == "self":
        raw = np.abs(np.diag(R))
    else:
        raw = np.sum(np.abs(R), axis=1)

    # Normalisation pour être dans [0, 1] avant passage au cône
    raw = raw - raw.min()
    denom = raw.max() - raw.min() + 1e-9
    radius = raw / denom
    return radius
