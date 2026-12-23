"""COSMO cavity of the ORCA 6 C-PCM Gaussian-charge (SwIG) scheme with the protocol-v5 radius table.

Per atom I with cavity radius R_I: a Lebedev grid with the number of points closest to 5 points/Å² of the atomic
sphere; Gaussian width ζ_k = ζ(N) / (R_I √w_k) (w_k = Lebedev weight, Σ w = 4π); switching function
S_k = Π_{J≠I} ½[1 + erf(ζ_k (|r_k − r_J| − R_J))]; segment area a_k = w_k R_I² S_k; segments with S_k < 1e-7 are
dropped. Reproduces the segments of the ORCA .cpcm file of the training data (positions ~3e-7 bohr, areas ~5e-9
relative).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import lebedev_rule
from scipy.special import erf

from .constants import BOHR

# Lebedev grid sizes available to the scheme, their polynomial order and ζ(N) as ORCA 6.1.1 writes it
# (G_width·R·√w of the .cpcm files).
ZETA = {50: 4.893, 110: 4.901, 194: 4.903, 302: 4.905, 434: 4.906, 590: 4.905}
ORDER = {50: 11, 110: 17, 194: 23, 302: 29, 434: 35, 590: 41}
POINT_DENSITY = 5.0          # target points per Å²
SWITCH_CUTOFF = 1e-7

# Cavity radii (Å), protocol v5. H C N O F Si P S Cl Br I: Klamt COSMO radii; B 2.048 (1.17 x 1.75);
# Li Be Na Mg Al K Ca Rb Sr Cs Ba: cation radii (Shannon 6-coordinate ionic radius + 0.8 Å);
# p-block and noble gases without a Klamt value: 1.17 x Mantina (2009) van der Waals radius.
# Transition metals, lanthanides, Po, Rn and period 7 are outside the protocol.
RADII_V5 = {
    1: 1.30, 5: 2.048, 6: 2.00, 7: 1.83, 8: 1.72, 9: 1.72, 14: 2.48, 15: 2.13, 16: 2.16, 17: 2.05, 35: 2.16, 53: 2.32,
    3: 1.56, 4: 1.25, 11: 1.82, 12: 1.52, 13: 1.34, 19: 2.18, 20: 1.80, 37: 2.32, 38: 1.98, 55: 2.47, 56: 2.15,
    31: 2.19, 32: 2.47, 33: 2.16, 34: 2.22, 49: 2.26, 50: 2.54, 51: 2.41, 52: 2.41, 81: 2.29, 82: 2.36, 83: 2.42,
    85: 2.36, 2: 1.64, 10: 1.80, 18: 2.20, 36: 2.36, 54: 2.53,
}

SYMBOLS = ("X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
           "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
           "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn").split()
SYM2Z = {s: z for z, s in enumerate(SYMBOLS) if z}

_GRIDS = {}


def _grid(n):
    if n not in _GRIDS:
        x, w = lebedev_rule(ORDER[n])
        _GRIDS[n] = (np.ascontiguousarray(x.T), np.asarray(w))        # unit vectors (n, 3), weights (Σ = 4π)
    return _GRIDS[n]


def atomic_numbers(elements):
    """Element symbols or atomic numbers -> int array."""
    out = []
    for e in elements:
        if isinstance(e, (int, np.integer)):
            out.append(int(e))
        else:
            s = str(e).strip()
            key = s[:1].upper() + s[1:].lower()
            if key not in SYM2Z:
                raise ValueError(f"unknown element symbol {e!r}")
            out.append(SYM2Z[key])
    return np.asarray(out, dtype=np.int64)


@dataclass
class Surface:
    """Segments in atomic units, as in the ORCA .cpcm file."""
    pos_bohr: np.ndarray        # (M, 3)
    area_bohr2: np.ndarray      # (M,)
    w4pi: np.ndarray            # (M,) Lebedev weight (Σ over a full sphere = 4π)
    switch: np.ndarray          # (M,) switching function F
    zeta: np.ndarray            # (M,) Gaussian exponent [1/bohr]
    atom: np.ndarray            # (M,) owning atom index
    area_A2: float = field(default=0.0)     # cavity area [Å²]
    volume_A3: float = field(default=0.0)   # cavity volume [Å³] (divergence theorem, radial normals)

    @property
    def pos_A(self):
        return self.pos_bohr * BOHR

    @property
    def area_A(self):
        return self.area_bohr2 * BOHR ** 2

    def __len__(self):
        return len(self.area_bohr2)


def build_surface(elements, coords_A, radii_A=None) -> Surface:
    """SwIG cavity of a molecule. coords_A (N, 3) in Å. radii_A: optional per-atom radii (Å) instead of the v5 table
    (CosMACE was trained on the v5 radii only: other radii raise its error several-fold)."""
    Z = atomic_numbers(elements)
    xyz = np.asarray(coords_A, float).reshape(-1, 3) / BOHR
    if len(Z) != len(xyz):
        raise ValueError(f"{len(Z)} elements but {len(xyz)} coordinates")
    if radii_A is None:
        missing = sorted({SYMBOLS[z] if z < len(SYMBOLS) else str(z) for z in Z if int(z) not in RADII_V5})
        if missing:
            raise ValueError(f"no protocol-v5 cavity radius for {missing} (supported: main group up to Ba, "
                             "Ga-Bi, noble gases; no transition metals, lanthanides, Po, Rn, period 7)")
        R = np.array([RADII_V5[int(z)] for z in Z]) / BOHR
    else:
        R = np.asarray(radii_A, float) / BOHR
    pos, area, w4, sw, zeta, owner = [], [], [], [], [], []
    for i in range(len(Z)):
        target = POINT_DENSITY * 4.0 * np.pi * (R[i] * BOHR) ** 2
        n = min(ZETA, key=lambda k: abs(k - target))
        u, w = _grid(n)
        P = xyz[i] + R[i] * u
        gw = ZETA[n] / (R[i] * np.sqrt(w))
        S = np.ones(len(u))
        for j in range(len(Z)):
            if j != i:
                S *= 0.5 * (1.0 + erf(gw * (np.linalg.norm(P - xyz[j], axis=1) - R[j])))
        keep = S > SWITCH_CUTOFF
        pos.append(P[keep]); area.append(w[keep] * R[i] ** 2 * S[keep]); w4.append(w[keep]); sw.append(S[keep])
        zeta.append(gw[keep]); owner.append(np.full(int(keep.sum()), i, dtype=np.int64))
    s = Surface(np.concatenate(pos), np.concatenate(area), np.concatenate(w4), np.concatenate(sw),
                np.concatenate(zeta), np.concatenate(owner))
    normal = s.pos_bohr - xyz[s.atom]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    s.area_A2 = float(s.area_bohr2.sum()) * BOHR ** 2
    s.volume_A3 = float((s.area_bohr2 * np.einsum("ij,ij->i", s.pos_bohr, normal)).sum() / 3.0) * BOHR ** 3
    return s
