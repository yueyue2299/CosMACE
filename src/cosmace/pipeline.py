"""Geometry -> CosMACE potential -> screening charges -> σ-profile, cavity area / volume, dielectric energy."""
import platform
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import MODEL_NAME, __version__
from .constants import AEFF_2002_V5
from .sac.profiles import LEVEL_NAMES, sac_profiles
from .sigma import average_sigma, sigma_grid, sigma_profile
from .solver import CG_RTOL, CG_RTOL_TURBO, solve
from .surface import SYMBOLS, Surface, atomic_numbers, build_surface

ROTATION_SEED = 20261029
_MODELS = {}


def get_model(device="cpu", omol_path=None):
    """Cached CosMACE instance per (device, MACE-OMol file)."""
    from .model import load_cosmace
    key = (str(device), str(omol_path))
    if key not in _MODELS:
        _MODELS[key] = load_cosmace(device, omol_path=omol_path)
    return _MODELS[key]


def rotations(n):
    """n rotation matrices: the identity, then n-1 fixed random rotations (seed 20261029)."""
    from scipy.spatial.transform import Rotation
    R = [np.eye(3)]
    if n > 1:
        R += list(Rotation.random(n - 1, random_state=ROTATION_SEED).as_matrix())
    return R


@dataclass
class Result:
    elements: list
    coords_A: np.ndarray            # geometry used (after relaxation if requested), input frame
    charge: int
    surface: Surface                # segments of the first orientation (= input frame)
    V: np.ndarray                   # volt, defined up to a constant
    q: np.ndarray                   # screening charges (e)
    sigma: np.ndarray               # q / area (e/Å²)
    sigma_avg: np.ndarray           # averaged σ (a_eff)
    sigma_grid: np.ndarray          # (101,) e/Å²
    profile: np.ndarray             # p(σ)·A (Å²), mean over orientations
    profiles: dict                  # COSMO-SAC profiles {"2002", "2010", "DHB"} (flat L·101), mean over orientations
    area_A2: float                  # cavity area (mean over orientations)
    volume_A3: float
    E_diel_kcal: float              # Gauss-corrected dielectric energy (mean over orientations)
    n_orientations: int
    meta: dict = field(default_factory=dict)

    def summary(self):
        return dict(model=MODEL_NAME, elements=list(self.elements), coords_A=self.coords_A.tolist(),
                    charge=self.charge, n_segments=len(self.surface), area_A2=self.area_A2, volume_A3=self.volume_A3,
                    E_diel_kcal_mol=self.E_diel_kcal,
                    n_orientations=self.n_orientations, sigma_grid=self.sigma_grid.tolist(),
                    profiles_A2={k: self._levels(k, v) for k, v in self.profiles.items()}, meta=self.meta)

    def _levels(self, name, flat):
        """One 101-point profile, or {level: 101-point profile} for the multi-level 2010 and DHB profiles."""
        names, m = LEVEL_NAMES.get(name), len(self.sigma_grid)
        return flat.tolist() if not names else {n: flat[i * m:(i + 1) * m].tolist() for i, n in enumerate(names)}


def predict(elements, coords_A, charge=0, *, optimize=False, n_orientations=1, device="cpu", aeff=AEFF_2002_V5,
            solver="auto", turbo=False, model=None, omol_path=None, allow_untrained_elements=False,
            relax_kwargs=None) -> Result:
    """σ-profile of one closed-shell molecule (or ion) at the given geometry.

    optimize        relax with MACE-OMol first (recommended unless the geometry already is a MACE-OMol minimum)
    n_orientations  average the profile over this many orientations of the molecule (the cavity discretisation is
                    tied to the lab frame); use >= 4 for production and >= 9 for regular chains / oligomers
    aeff            a_eff (Å²) of the charge averaging; default = the 2002 parameter set
    turbo           stop the iterative (CG) charge solve at a relative residual of 1e-6 instead of 1e-10: about
                    half the iterations for large molecules; up to 12,000 cavity segments the charges are solved
                    exactly (LU) and nothing changes
    """
    Z = atomic_numbers(elements)
    coords = np.asarray(coords_A, float).reshape(-1, 3)
    model = model or get_model(device, omol_path)
    model.check_inputs(Z, charge, allow_untrained_elements)
    rtol = CG_RTOL_TURBO if turbo else CG_RTOL
    meta = dict(cosmace=__version__, device=str(device), solver=solver, turbo=bool(turbo), cg_rtol=rtol, aeff=aeff,
                python=platform.python_version(), optimized=bool(optimize), warnings=[])
    if int(n_orientations) > 1:
        meta["rotation_seed"] = ROTATION_SEED      # orientations 2..N: fixed random rotations about the centroid
    t_relax = None
    if optimize:
        from .optimize import relax
        coords, info = relax(Z, coords, charge, omol_path=omol_path, device=device, **(relax_kwargs or {}))
        info = dict(info)
        t_relax = info.pop("time_s", None)
        meta["relax"] = info
        if not info["converged"]:
            meta["warnings"].append(f"MACE-OMol relaxation did not converge: fmax {info['fmax_eV_A']:.2e} eV/Å after "
                                    f"{info['steps']} steps (target {info['fmax_target']:g} eV/Å)")
    t0 = time.perf_counter()                     # CosMACE: cavity, potential, charges, profiles (all orientations)
    centre = coords.mean(0)
    profiles, areas, vols, energies, first = [], [], [], [], None
    multi = {}
    symbols = [SYMBOLS[z] for z in Z]
    for k, R in enumerate(rotations(int(n_orientations))):
        xyz = (coords - centre) @ R.T + centre
        s = build_surface(Z, xyz)
        V = model(Z, xyz, charge, s.pos_A, allow_untrained_elements=allow_untrained_elements).cpu().numpy()
        V = V.astype(float)
        ch = solve(s, V, charge, method=solver, device=device, rtol=rtol)
        area = s.area_A
        sig = ch.q / area
        sa = average_sigma(s.pos_A, area, sig, aeff=aeff)
        _, prf, nout = sigma_profile(sa, area)
        if nout:
            meta["warnings"].append(f"orientation {k}: {nout} segments outside ±0.05 e/Å² (area put in the edge bins)")
        profiles.append(prf); areas.append(s.area_A2); vols.append(s.volume_A3); energies.append(ch.E_diel_kcal)
        models = ("2010", "DHB") if k == 0 or multi else ()
        try:
            for name, p in sac_profiles(symbols, xyz, s.pos_A, area, s.atom, sa, models=models).items():
                multi.setdefault(name, []).append(p)
        except ValueError as e:                  # element without H-bond typing rules: 2002 profile only
            meta["warnings"].append(f"no 2010 / DHB profiles: {e}")
            multi = {}
        if k == 0:
            meta["solver_used"] = ch.method
            first = (s, V, ch.q, sig, sa)
    meta["time_s"] = {"mace_omol_relax": None if t_relax is None else round(t_relax, 3),   # wall time spent,
                      "cosmace": round(time.perf_counter() - t0, 3)}                         # model loading not counted
    for w in meta["warnings"]:
        warnings.warn(w)
    P = np.array(profiles)
    s, V, q, sig, sa = first
    allp = {"2002": P.mean(0)} | {name: np.mean(v, axis=0) for name, v in multi.items()}
    return Result(symbols, coords, int(charge), s, V, q, sig, sa, sigma_grid(), P.mean(0), allp,
                  float(np.mean(areas)), float(np.mean(vols)), float(np.mean(energies)),
                  int(n_orientations), meta)
