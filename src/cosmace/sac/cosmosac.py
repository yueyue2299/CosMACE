"""COSMO-SAC activity coefficients from (multi-level) σ-profiles for the three parameter sets.

Segment activity on the flat L·101 profile: ln Γ_m = −ln Σ_n (p_n / Σp) exp[−ΔW_mn(T)/RT + ln Γ_n], solved by
fixed-point iteration with Anderson acceleration (depth 5). ln γ_i = Σ_m p_i,m [ln Γ_S,m − ln Γ_i,m] / a_eff + ln γ_i^SG.

ΔW (kcal/mol), paper convention:
  2002     c_es ½(σm+σn)² + c_hb ½ max(0, σacc − σ_hb) min(0, σdon + σ_hb),  c = f_pol K a^1.5, K = 1.07 √(4π) 332.06
  2010     (A_ES + B_ES/T²)(σm+σn)²  − C_ij (σm − σn)² if σm σn < 0, between H-bond levels i, j ∈ {OH, OT}
  DHB      (A_ES + B_ES/T²)(σm+σn)²  + C_hb max(0, σacc − σ_hb) min(0, σdon + σ_hb) between two HB segments
"""
import numpy as np

from .params import load_params

RGAS = 1.987e-3                                                 # kcal/(mol K)
K_PREFAC = 1.07 * np.sqrt(4.0 * np.pi) * 332.06
BINS = np.arange(-0.05, 0.05 + 1e-12, 0.001)                     # exchange-energy grid (101 points)
_SM, _SN = BINS[:, None], BINS[None, :]
M1 = 0.5 * (_SM + _SN) ** 2


def m2(sigma_hb):
    return 0.5 * (np.maximum(0.0, np.maximum(_SM, _SN) - sigma_hb) * np.minimum(0.0, np.minimum(_SM, _SN) + sigma_hb))


def exchange_matrix(a_eff, a_hb, f_pol, sigma_hb=0.0084):
    """2002 form ΔW (101, 101)."""
    return f_pol * K_PREFAC * a_eff ** 1.5 * M1 + f_pol * K_PREFAC * a_hb ** 1.5 * m2(sigma_hb)


def segment_lngamma(prf, T, dW, tol=1e-9, maxiter=500, depth=5):
    """ln Γ of a flat (mixture) profile p·A at T [K]; tol on Σ (residual)²."""
    prf = np.asarray(prf, float)
    A = prf.sum()
    nz = prf > 0
    ndw = -dW[:, nz] / (RGAS * T)
    p = prf[nz]
    lnG = np.zeros(len(prf))
    X, G, F = [], [], []
    for _ in range(maxiter):
        gx = -np.log((p[None, :] * np.exp(ndw + lnG[nz][None, :])).sum(1) / A)
        f = gx - lnG
        chk = float((f * f).sum())
        X.append(lnG.copy()); G.append(gx); F.append(f)
        if len(X) > depth + 1:
            X.pop(0); G.pop(0); F.pop(0)
        if len(F) == 1:
            lnG = G[-1]
        else:
            Fm, Gm = np.column_stack(F), np.column_stack(G)
            c, *_ = np.linalg.lstsq(Fm[:, 1:] - Fm[:, :1], -Fm[:, 0], rcond=None)
            th = np.empty(Fm.shape[1]); th[0] = 1.0 - c.sum(); th[1:] = c
            lnG = Gm @ th
        if chk < tol:
            return lnG
    raise RuntimeError(f"segment activity did not converge in {maxiter} iterations")


def sg_combinatorial(x1, areas, volumes, z=5.0, area_ref=79.531954):
    x = np.array([x1, 1.0 - x1])
    r = volumes / float((x * volumes).sum())
    q = areas / float((x * areas).sum())
    return 1.0 - r + np.log(r) - z * (areas / area_ref) * (1.0 - r / q + np.log(r / q))


class COSMOSAC:
    """Binary ln γ with one of the parameter sets "2002", "2010", "DHB". Profiles: the flat arrays of
    cosmace.sac.profiles.sac_profiles (or Result.profiles of cosmace.predict) for the same set."""

    LEVELS = {"2002": 1, "2010": 3, "DHB": 2}

    def __init__(self, name="2002", tol=1e-9):
        self.name, self.tol = name, tol
        self.p = p = load_params(name)["parameters"]
        self.a_eff = p["a_eff_A2"]
        self.nlevel = self.LEVELS[name]
        n = len(BINS)
        if name == "2002":
            self._dW0 = exchange_matrix(p["a_eff_A2"], p["a_hb_A2"], p["f_pol"], p["sigma_hb"])
        elif name == "2010":
            self._E = np.tile(M1, (3, 3))
            H = np.zeros((3 * n, 3 * n))
            hb = lambda C: np.where(_SM * _SN < 0, -C * (_SM - _SN) ** 2, 0.0)
            for (i, j), C in {(1, 1): p["C_OH_OH"], (2, 2): p["C_OT_OT"], (1, 2): p["C_OH_OT"],
                              (2, 1): p["C_OH_OT"]}.items():
                H[i * n:(i + 1) * n, j * n:(j + 1) * n] = hb(C)
            self._H = H
        else:
            self._E = np.tile(M1, (2, 2))
            H = np.zeros((2 * n, 2 * n))
            H[n:, n:] = (2.0 * p["C_hb"]) * m2(p["sigma_hb"])
            self._H = H
        self._cache = {}

    def dW(self, T):
        if self.name == "2002":
            return self._dW0
        if T not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[T] = (2.0 * (self.p["A_ES"] + self.p["B_ES"] / (T * T))) * self._E + self._H
        return self._cache[T]

    def lngamma(self, prof1, prof2, AV1, AV2, T, x1):
        """(ln γ1, ln γ2) of a binary mixture; AV = (cavity area Å², volume Å³), T in K, x1 mole fraction of 1."""
        p1, p2 = np.asarray(prof1, float), np.asarray(prof2, float)
        if len(p1) != self.nlevel * len(BINS) or len(p2) != len(p1):
            raise ValueError(f"{self.name} needs profiles of {self.nlevel} x {len(BINS)} values")
        dW = self.dW(T)
        mix = segment_lngamma(x1 * p1 + (1.0 - x1) * p2, T, dW, self.tol)
        g1 = segment_lngamma(p1, T, dW, self.tol)
        g2 = segment_lngamma(p2, T, dW, self.tol)
        comb = sg_combinatorial(x1, np.array([AV1[0], AV2[0]], float), np.array([AV1[1], AV2[1]], float))
        return (float((p1 * (mix - g1)).sum() / self.a_eff) + comb[0],
                float((p2 * (mix - g2)).sum() / self.a_eff) + comb[1])


def COSMOSAC2002(tol=1e-9):
    return COSMOSAC("2002", tol)
