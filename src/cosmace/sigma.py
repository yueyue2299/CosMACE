"""σ = q / area, COSMO-SAC charge averaging and the σ-profile.

Averaging (COSMO-SAC 2002 form, r_av² = a_eff / π):
    σ̄_v = Σ_u w_uv σ_u / Σ_u w_uv,  w_uv = r_u² r_av² / (r_u² + r_av²) · exp(−f_decay d_uv² / (r_u² + r_av²)),
    r_u² = a_u / π, f_decay = 3.571064.
Pairs whose Gaussian factor is below 1e-12 for the largest segment are skipped (neighbour list).
Profile: p(σ)·A on 101 points from −0.05 to +0.05 e/Å²; each segment's area is split linearly between its two
neighbouring grid points; a segment outside the grid puts its whole area on the nearest edge point (counted).
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from .constants import AAVG, AEFF_2002_V5, SIGMA_INTERVAL, SIGMA_RANGE


def average_sigma(pos_A, area_A, sigma, aeff=AEFF_2002_V5, aavg=AAVG, rel_tol=1e-12):
    pos_A, area_A, sigma = (np.asarray(a, float) for a in (pos_A, area_A, sigma))
    ru2 = area_A / np.pi
    rv2 = aeff / np.pi
    rc = float(np.sqrt((ru2.max() + rv2) * np.log(1.0 / rel_tol) / aavg))
    tree = cKDTree(pos_A)
    D = tree.sparse_distance_matrix(tree, rc, output_type="coo_matrix")
    off = D.row != D.col
    n = len(sigma)
    i = np.concatenate([D.row[off], np.arange(n)])
    j = np.concatenate([D.col[off], np.arange(n)])
    d = np.concatenate([D.data[off], np.zeros(n)])
    den = ru2[j] + rv2
    w = (ru2[j] * rv2 / den) * np.exp(-aavg * d * d / den)
    W = coo_matrix((w, (i, j)), shape=(n, n)).tocsr()
    return (W @ sigma) / np.asarray(W.sum(1)).ravel()


def sigma_grid(sigma_range=SIGMA_RANGE, interval=SIGMA_INTERVAL):
    n = int(round(sigma_range / interval))
    return np.round(np.arange(-n, n + 1) * interval, 10)        # -0.05, -0.049, ... without float tails


def sigma_profile(sigma_avg, area_A, sigma_range=SIGMA_RANGE, interval=SIGMA_INTERVAL):
    """(grid, p(σ)·A [Å²], number of segments outside the grid)."""
    s = np.asarray(sigma_avg, float)
    a = np.asarray(area_A, float)
    bins = sigma_grid(sigma_range, interval)
    M = len(bins)
    prf = np.zeros(M)
    k = np.floor((s - bins[0]) / interval).astype(np.int64)
    out = (k < 0) | (k >= M - 1)
    np.add.at(prf, np.where(k[out] < 0, 0, M - 1), a[out])
    k, s, a = k[~out], s[~out], a[~out]
    np.add.at(prf, k, a * (bins[k + 1] - s) / interval)
    np.add.at(prf, k + 1, a * (s - bins[k]) / interval)
    return bins, prf, int(out.sum())
