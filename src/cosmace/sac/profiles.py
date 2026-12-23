"""σ-profiles of the three COSMO-SAC variants from one set of averaged segment charge densities.

A profile with L levels is one flat array of L·101 values (level-major), p(σ)·A in Å²:
  2002     1 level
  2010     3 levels (non-HB, OH, OT); on the OH / OT levels the fraction P_HB(σ) = 1 − exp(−σ²/(2σ0²)), σ0 = 0.007,
           is kept bin by bin and the rest moves to the non-HB level of the same bin
  DHB      2 levels (non-HB, HB) at the R_cut of the parameter set
"""
import numpy as np

from ..sigma import sigma_grid
from .params import load_params

LEVEL_NAMES = {"2002": None, "2010": ("nhb", "OH", "OT"), "DHB": ("nhb", "HB")}   # levels of the flat arrays, in order
from .typing import codes_2010, levels_2010, levels_dhb, neighbours

SIGMA_0 = 0.007
_GRID = sigma_grid()
M = len(_GRID)
INTERVAL = 0.001


def bin_levels(sigma_avg, area_A, level, nlevel):
    """(flat profile of nlevel·101 values, number of segments outside ±0.05 e/Å² put in the edge bins)."""
    s = np.asarray(sigma_avg, float)
    a = np.asarray(area_A, float)
    lev = np.asarray(level, int)
    tmp = np.floor((s - _GRID[0]) / INTERVAL).astype(int)
    out = (tmp < 0) | (tmp >= M - 1)
    t = np.clip(tmp, 0, M - 2)
    lval = a * (_GRID[t + 1] - s) / INTERVAL
    hval = a * (s - _GRID[t]) / INTERVAL
    lo, hi = t.copy(), t + 1
    edge = np.where(tmp < 0, 0, M - 1)
    lo[out], hi[out] = edge[out], edge[out]
    lval[out], hval[out] = a[out], 0.0
    idx = np.stack([lo, hi], axis=1) + (lev * M)[:, None]
    prf = np.zeros(nlevel * M)
    np.add.at(prf, idx.ravel(), np.stack([lval, hval], axis=1).ravel())
    return prf, int(out.sum())


def damp_hb_levels(prf, nlevel, sigma0=SIGMA_0):
    out = prf.copy()
    keep = 1.0 - np.exp(-((_GRID / sigma0) ** 2) / 2.0)
    for lv in range(1, nlevel):
        sl = slice(lv * M, (lv + 1) * M)
        tmp = out[sl].copy()
        out[sl] = tmp * keep
        out[:M] += tmp - out[sl]
    return out


def sac_profiles(elements, coords_A, seg_pos_A, area_A, owner, sigma_avg, models=("2002", "2010", "DHB")):
    """{model: flat profile} for one molecule. elements: symbols; owner: atom index of every segment; sigma_avg:
    averaged σ (a_eff 5.962593, as all three sets use). 2010 / DHB need typable elements (see cosmace.sac.typing)."""
    elements = [str(e) for e in elements]
    s = np.asarray(sigma_avg, float)
    out = {}
    if "2002" in models:
        out["2002"] = bin_levels(s, area_A, np.zeros(len(s), int), 1)[0]
    if "2010" in models or "DHB" in models:
        nb = neighbours(elements, coords_A)
        if "2010" in models:
            p3, _ = bin_levels(s, area_A, levels_2010(codes_2010(elements, nb), np.asarray(owner), s), 3)
            out["2010"] = damp_hb_levels(p3, 3, load_params("2010")["parameters"]["sigma_0"])
        if "DHB" in models:
            R_cut = load_params("DHB")["parameters"]["R_cut_A"]
            lev = levels_dhb(elements, coords_A, seg_pos_A, np.asarray(owner), s, R_cut, nbrs=nb)
            out["DHB"] = bin_levels(s, area_A, lev, 2)[0]
    return out
