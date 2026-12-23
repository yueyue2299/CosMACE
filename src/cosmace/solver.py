"""Screening charges from the potential: the ORCA C-PCM (Gaussian charge, SwIG) linear system, ε -> ∞.

    A_ij = erf(ζ_ij r_ij) / r_ij,  ζ_ij = ζ_i ζ_j / √(ζ_i² + ζ_j²);   A_ii = ζ_i √(2/π) / F_i      (atomic units)
    q* = −A⁻¹ φ,  φ = V / 27.211386245
    q  = q* − c A⁻¹1,  c = (Σq* − Q_s) / 1ᵀA⁻¹1,  Q_s = −(total charge)         outlying-charge correction (Gauss)
    E_diel = ½ (φ + c)ᵀ q                                                        Gauss-corrected dielectric energy
q and E_diel are exactly invariant to a constant added to V (the model predicts V up to such a constant).
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.special import erf

from .constants import HART2V, HARTREE_KCAL

LU_MAX_SEGMENTS = 12_000      # dense LU up to this size (1.2 GB matrix); matrix-free CG above
CG_RTOL = 1e-10               # CG stop: relative residual of both columns
CG_RTOL_TURBO = 1e-6          # turbo: about 0.55x the iterations; σ-profiles within 1e-5 relative L1 of the exact
                              # solution on the molecules above 12,000 segments we tested (12,102-147,539)


@dataclass
class Charges:
    q_raw: np.ndarray          # q* (e)
    q: np.ndarray              # corrected screening charges (e), Σ q = −(total charge)
    Ainv1: np.ndarray
    c: float                   # Gauss correction (hartree / e)
    E_diel_Eh: float
    method: str
    iterations: int = 0
    residual: float = 0.0

    @property
    def E_diel_kcal(self):
        return self.E_diel_Eh * HARTREE_KCAL


def build_A(pos_bohr, zeta, switch, block=2048):
    """Dense C-PCM matrix (M, M) in atomic units, built in row blocks."""
    pos, z, F = (np.asarray(a, float) for a in (pos_bohr, zeta, switch))
    M = len(z)
    A = np.empty((M, M))
    for i0 in range(0, M, block):
        i1 = min(M, i0 + block)
        r = np.sqrt(((pos[i0:i1, None, :] - pos[None, :, :]) ** 2).sum(-1))
        zij = z[i0:i1, None] * z[None, :] / np.sqrt(z[i0:i1, None] ** 2 + z[None, :] ** 2)
        idx = np.arange(i0, i1)
        r[idx - i0, idx] = 1.0
        blk = erf(zij * r) / r
        blk[idx - i0, idx] = z[i0:i1] * np.sqrt(2.0 / np.pi) / F[i0:i1]
        A[i0:i1] = blk
    return A


def cg_solve(pos_bohr, zeta, switch, B, device="cpu", rtol=CG_RTOL, maxiter=5000, block_elems=4e7):
    """A X = B (columns) by Jacobi-preconditioned conjugate gradients in float64; A is never stored (row blocks
    rebuilt from the positions at every product). Returns (X, iterations, max relative residual)."""
    import torch
    dev = torch.device(device)
    P = torch.as_tensor(np.asarray(pos_bohr, float), dtype=torch.float64, device=dev)
    Z = torch.as_tensor(np.asarray(zeta, float), dtype=torch.float64, device=dev)
    diag = Z * np.sqrt(2.0 / np.pi) / torch.as_tensor(np.asarray(switch, float), dtype=torch.float64, device=dev)
    M = len(Z)
    bs = max(1, int(block_elems // M))

    def matvec(X):
        Y = torch.empty_like(X)
        for i0 in range(0, M, bs):
            i1 = min(M, i0 + bs)
            r = torch.cdist(P[i0:i1], P)
            zij = Z[i0:i1, None] * Z[None, :] / torch.sqrt(Z[i0:i1, None] ** 2 + Z[None, :] ** 2)
            idx = torch.arange(i0, i1, device=dev)
            r[idx - i0, idx] = 1.0
            blk = torch.erf(zij * r) / r
            blk[idx - i0, idx] = 0.0
            Y[i0:i1] = blk @ X
        return Y + diag[:, None] * X

    Bt = torch.as_tensor(np.asarray(B, float), dtype=torch.float64, device=dev)
    X = Bt / diag[:, None]
    R = Bt - matvec(X)
    Zp = R / diag[:, None]
    Pd = Zp.clone()
    rz = (R * Zp).sum(0)
    bn = torch.linalg.norm(Bt, dim=0)
    it = 0
    for it in range(1, maxiter + 1):
        AP = matvec(Pd)
        alpha = rz / (Pd * AP).sum(0)
        X += alpha * Pd
        R -= alpha * AP
        rel = torch.linalg.norm(R, dim=0) / bn
        if not bool(torch.isfinite(rel).all()):
            raise FloatingPointError(f"CG residual not finite at iteration {it}")
        if bool((rel <= rtol).all()):
            break
        Zp = R / diag[:, None]
        rz_new = (R * Zp).sum(0)
        Pd = Zp + (rz_new / rz) * Pd
        rz = rz_new
    res = float((torch.linalg.norm(Bt - matvec(X), dim=0) / bn).max())
    if res > max(rtol * 10, 1e-8):
        raise RuntimeError(f"CG did not converge: relative residual {res:.2e} after {it} iterations")
    return X.cpu().numpy(), it, res


def solve(surface, V_volt, charge=0, method="auto", device="cpu", rtol=CG_RTOL) -> Charges:
    """Screening charges and dielectric energy from V [volt] on the segments of `surface`.
    rtol is the CG stop (relative residual); LU is exact and ignores it."""
    phi = np.asarray(V_volt, float) / HART2V
    M = len(phi)
    if M != len(surface):
        raise ValueError(f"{M} potentials for {len(surface)} segments")
    if method == "auto":
        method = "lu" if M <= LU_MAX_SEGMENTS else "cg"
    B = np.column_stack([phi, np.ones(M)])
    it, res = 0, 0.0
    if method == "lu":
        X = lu_solve(lu_factor(build_A(surface.pos_bohr, surface.zeta, surface.switch)), B)
    elif method == "cg":
        X, it, res = cg_solve(surface.pos_bohr, surface.zeta, surface.switch, B, device=device, rtol=rtol)
    else:
        raise ValueError(f"method {method!r}: 'auto', 'lu' or 'cg'")
    q_raw, Ainv1 = -X[:, 0], X[:, 1]
    c = (q_raw.sum() + float(charge)) / Ainv1.sum()          # Q_s = −charge
    q = q_raw - c * Ainv1
    return Charges(q_raw, q, Ainv1, float(c), float(0.5 * (phi + c) @ q), method, it, res)
