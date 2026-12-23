"""Hydrogen-bond typing of atoms and segments for COSMO-SAC 2010 and COSMO-SAC(DHB).

Connectivity: atoms i, j are bonded if d_ij ≤ 1.15 (r_i + r_j) with the covalent radii below (Lin-group table;
Cordero et al. 2008 for B, Si, P, Ge, As, Se, Br, Sn, Sb, Te, I). Other elements cannot be typed (ValueError).

COSMO-SAC 2010 (Hsieh, Sandler & Lin 2010): atom codes O −1 / −5 (bonded to H), N −1 / −2 (bonded to H) / −7 (three
C neighbours), F −1 / −3 (bonded to H); H by its first neighbour: O 5, N 2, F 3. Levels: OH = codes ±3, ±5, ±6;
OT = ±1, ±2, ±7. A segment takes its atom's level only if code · σ̄ < 0 (acceptor atoms with σ̄ > 0, donor H with
σ̄ < 0); an O bonded to H is always OH-type.

COSMO-SAC(DHB) (Chen & Lin 2017): VSEPR hydrogen-bond centres at the cavity radius of each typed atom — two sp³
lone-pair directions for an O with two neighbours; for a terminal O on a three-coordinated atom, one point opposite each
of that atom's other two bonds (plus a third, opposite their sum and toward the neighbour, when the neighbour is S or
P); N with three neighbours: both normals if planar (1 − |cos| < 0.03407 for every pair of bond-plane normals),
otherwise opposite the bond sum; N with one or two neighbours: opposite the bond sum; H: opposite its bond.
"Far" atoms (F, and a terminal O whose neighbour is not three-coordinated): one point toward the neighbour, and a
segment counts as H-bonding if it lies FARTHER than R_cut from it. Otherwise a segment counts if it lies within
R_cut of the nearest centre of its own atom (un-averaged segment positions) and code · σ̄ < 0.
"""
import math

import numpy as np

from ..surface import RADII_V5, SYM2Z

BOND_TOL = 1.15
COVALENT_A = {"H": 0.37, "He": 0.00, "C": 0.77, "N": 0.74, "O": 0.74, "F": 0.72, "Na": 1.66, "S": 1.04, "Cl": 0.99,
              "Pt": 1.21, "B": 0.84, "Si": 1.11, "P": 1.07, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20,
              "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39}
LEVEL_2010 = {-5: 1, 5: 1, -3: 1, 3: 1, -6: 1, 6: 1, -1: 2, 1: 2, -2: 2, 2: 2, -7: 2, 7: 2}   # 1 OH, 2 OT
TAN55 = math.tan(54.75 * math.pi / 180.0)
PLANAR_1MCOS = 0.03407


def neighbours(elements, coords):
    """Bonded neighbours of every atom (ascending index)."""
    for e in elements:
        if str(e) not in COVALENT_A:
            raise ValueError(f"no covalent radius for {e}: H-bond typing (2010 / DHB) is not defined")
    r = np.array([COVALENT_A[str(e)] for e in elements])
    X = np.asarray(coords, float)
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    bonded = d <= BOND_TOL * (r[:, None] + r[None, :])
    np.fill_diagonal(bonded, False)
    return [np.nonzero(bonded[i])[0] for i in range(len(r))]


# ------------------------------------------------------------------------------------------------ COSMO-SAC 2010
def codes_2010(elements, nbrs):
    el = [str(e) for e in elements]
    code = np.zeros(len(el), int)
    for i, e in enumerate(el):
        nb = [el[j] for j in nbrs[i]]
        if e == "O":
            code[i] = -5 if "H" in nb else -1
        elif e == "N":
            code[i] = -7 if nb.count("C") == 3 else (-2 if "H" in nb else -1)
        elif e == "F":
            code[i] = -3 if "H" in nb else -1
        elif e == "H" and len(nb):
            code[i] = {"O": 5, "N": 2, "F": 3}.get(nb[0], 0)
    return code


def levels_2010(codes, owner, sigma_avg):
    """Per segment: 0 non-HB, 1 OH, 2 OT."""
    c = codes[owner]
    lev = np.array([LEVEL_2010.get(int(x), 0) for x in c])
    return np.where(c * np.asarray(sigma_avg) < 0, lev, 0)


# ------------------------------------------------------------------------------------------------ COSMO-SAC(DHB)
def _unit(v):
    return v / np.linalg.norm(v)


def codes_dhb(elements, nbrs):
    el = [str(e) for e in elements]
    code = np.zeros(len(el), int)
    for i, e in enumerate(el):
        n = len(nbrs[i])
        if e == "O":
            if n == 1:
                code[i] = -4
            elif n == 2:
                code[i] = -1 - sum(el[j] == "C" for j in nbrs[i])
        elif e == "N":
            code[i] = {3: -5, 2: -7, 1: -8}.get(n, 0)
        elif e == "F":
            if n == 0:
                raise ValueError("F without a neighbour: no DHB rule")
            code[i] = -9
        elif e == "H" and n:
            code[i] = {"O": 2, "N": 5, "F": 9}.get(el[nbrs[i][0]], 0)
    return code


def _n_planar(b):
    u = [_unit(x) for x in b]
    n = [_unit(np.cross(u[i], u[j])) for i, j in ((0, 1), (0, 2), (1, 2))]
    planar = all((1.0 - abs(float(n[a] @ n[c]))) < PLANAR_1MCOS for a, c in ((0, 1), (0, 2), (1, 2)))
    return planar, _unit(np.cross(u[0], u[1]) + np.cross(u[1], u[2]) + np.cross(u[2], u[0]))


def hbc_points(elements, coords, nbrs, codes):
    """(centres per atom: list of (k, 3) arrays in Å, far flag per atom, codes with −6 for planar N)."""
    el = [str(e) for e in elements]
    X = np.asarray(coords, float)
    R = np.array([RADII_V5[SYM2Z[e]] for e in el])
    codes = codes.copy()
    pts, far = [np.zeros((0, 3)) for _ in el], np.zeros(len(el), bool)
    for i, e in enumerate(el):
        if codes[i] == 0:
            continue
        P, nb = X[i], list(nbrs[i])
        if e == "O" and len(nb) == 1:
            bb = nb[0]
            if len(nbrs[bb]) == 3:
                others = [j for j in nbrs[bb] if j != i]
                u = [_unit(X[j] - X[bb]) for j in others]
                p = [P - uj * R[i] for uj in u]
                if el[bb] in ("S", "P"):
                    p.append(P - _unit(-u[0] - u[1] + _unit(X[bb] - P)) * R[i])
                pts[i] = np.array(p)
            else:
                pts[i], far[i] = (P + _unit(X[bb] - P) * R[i])[None, :], True
        elif e == "O":
            b = [X[j] - P for j in nb]
            avg = _unit(-sum(_unit(x) for x in b))
            nrm = np.cross(b[0], b[1])
            nrm = nrm * TAN55 / np.linalg.norm(nrm)
            s = np.linalg.norm(avg + nrm)
            pts[i] = np.array([P + (avg + nrm) * R[i] / s, P + (avg - nrm) * R[i] / s])
        elif e == "N":
            b = [X[j] - P for j in nb]
            planar, n = _n_planar(b) if len(nb) == 3 else (False, None)
            if planar:
                codes[i] = -6
                pts[i] = np.array([P + n * R[i], P - n * R[i]])
            else:
                pts[i] = (P + _unit(-sum(_unit(x) for x in b)) * R[i])[None, :]
        elif e == "F":
            pts[i], far[i] = (P + _unit(X[nb[0]] - P) * R[i])[None, :], True
        elif e == "H":
            pts[i] = (P - _unit(X[nb[0]] - P) * R[i])[None, :]
    return pts, far, codes


def segment_hbc_geometry(seg_pos_A, owner, pts, far):
    """Per segment: squared distance to the nearest centre of its atom (inf if none) and the atom's far flag."""
    d2 = np.full(len(seg_pos_A), np.inf)
    for i, p in enumerate(pts):
        if len(p) == 0:
            continue
        s = owner == i
        if s.any():
            d2[s] = (((seg_pos_A[s][:, None, :] - p[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    return d2, far[owner]


def levels_dhb(elements, coords, seg_pos_A, owner, sigma_avg, R_cut, nbrs=None):
    """Per segment: 1 H-bonding, 0 not."""
    nbrs = neighbours(elements, coords) if nbrs is None else nbrs
    pts, far, codes = hbc_points(elements, coords, nbrs, codes_dhb(elements, nbrs))
    d2, far_seg = segment_hbc_geometry(np.asarray(seg_pos_A, float), owner, pts, far)
    cs = codes[owner]
    ok = (cs != 0) & (cs * np.asarray(sigma_avg) < 0)
    inside = np.where(far_seg, d2 > R_cut * R_cut, d2 <= R_cut * R_cut)
    return (ok & inside).astype(int)
