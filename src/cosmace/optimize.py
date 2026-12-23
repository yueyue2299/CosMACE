"""Geometry relaxation with MACE-OMol (the geometries CosMACE was trained and validated on are MACE-OMol / ωB97M-V
minima; clashed or far-from-minimum structures give wrong potentials)."""
import time

import numpy as np

from . import _compat  # noqa: F401  (before mace / e3nn)
from .omol import omol_model_path
from .surface import atomic_numbers


def relax(elements, coords_A, charge=0, *, omol_path=None, fmax=1e-3, steps=5000, device="cpu", dtype="float64"):
    """MACE-OMol local minimum (ASE LBFGS, fmax in eV/Å, closed-shell singlet). Returns (coords Å, info dict).
    Conformer choice is the user's: this only relaxes the given starting structure."""
    from ase import Atoms
    from ase.optimize import LBFGS
    from mace.calculators import mace_omol

    at = Atoms(numbers=atomic_numbers(elements), positions=np.asarray(coords_A, float))
    at.info["charge"] = int(charge)
    at.info["spin"] = 1
    at.calc = mace_omol(model=str(omol_model_path(omol_path)), device=device, default_dtype=dtype)
    opt = LBFGS(at, logfile=None)
    t0 = time.perf_counter()                     # model loading above is not timed
    converged = bool(opt.run(fmax=fmax, steps=steps))
    f = at.get_forces()
    t = time.perf_counter() - t0
    info = dict(converged=converged, steps=int(opt.nsteps), fmax_eV_A=float(np.sqrt((f ** 2).sum(1)).max()),
                energy_eV=float(at.get_potential_energy()), fmax_target=fmax, dtype=dtype, time_s=t)
    return at.get_positions().copy(), info
