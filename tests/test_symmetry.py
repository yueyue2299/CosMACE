"""Exact symmetries of the model and the chain: rotating or inverting the molecule together with its cavity points, or
reordering its atoms, leaves V (and everything computed from it) unchanged up to float32 rounding.

Rebuilding the cavity after a rotation is a different test: the cavity's Lebedev grids are fixed in the laboratory
frame, so the points themselves change (see the orientation averaging in the model card)."""
import dataclasses

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cosmace.constants import BOHR
from cosmace.model import load_cosmace
from cosmace.sigma import average_sigma, sigma_profile
from cosmace.solver import solve
from cosmace.surface import build_surface

TOL_V = 2e-5            # V; float32 rounding of potentials of a few volt (measured <= 5e-6)
AMMONIUM = (np.array([7, 1, 1, 1, 1]),
            np.array([[0.0, 0.0, 0.0], [0.593, 0.593, 0.593], [-0.593, -0.593, 0.593], [-0.593, 0.593, -0.593],
                      [0.593, -0.593, -0.593]]), 1)


@pytest.fixture(scope="module")
def model():
    return load_cosmace("cpu")


def _mols(vle139):
    out = [(vle139.mol(i)["Z"], vle139.mol(i)["coords"], 0) for i in (0, 42, 99)]
    big = max(range(len(vle139)), key=lambda i: len(vle139.mol(i)["Z"]))
    return out + [(vle139.mol(big)["Z"], vle139.mol(big)["coords"], 0), AMMONIUM]


def test_rotation_inversion_permutation(model, vle139):
    rots = Rotation.random(5, random_state=1).as_matrix()
    for Z, xyz, Q in _mols(vle139):
        pts = build_surface(Z, xyz).pos_A
        c = xyz.mean(0)
        V0 = model(Z, xyz, Q, pts).numpy()
        for R in rots:
            V = model(Z, (xyz - c) @ R.T + c, Q, (pts - c) @ R.T + c).numpy()
            assert np.abs(V - V0).max() <= TOL_V
        assert np.abs(model(Z, -xyz, Q, -pts).numpy() - V0).max() <= TOL_V          # mirror image
        p = np.random.default_rng(0).permutation(len(Z))
        assert np.abs(model(Z[p], xyz[p], Q, pts).numpy() - V0).max() <= TOL_V     # atom order


def test_chain_is_invariant(model, vle139):
    """Rotating molecule and cavity together: same screening charges, σ-profile and dielectric energy."""
    m = vle139.mol(42)
    Z, xyz = m["Z"], m["coords"]
    s = build_surface(Z, xyz)
    R = Rotation.random(1, random_state=7).as_matrix()[0]
    c = xyz.mean(0)
    s_rot = dataclasses.replace(s, pos_bohr=(s.pos_bohr - c / BOHR) @ R.T + c / BOHR)
    out = []
    for surf, x in ((s, xyz), (s_rot, (xyz - c) @ R.T + c)):
        V = model(Z, x, 0, surf.pos_A).numpy().astype(float)
        ch = solve(surf, V, 0)
        _, p, _ = sigma_profile(average_sigma(surf.pos_A, surf.area_A, ch.q / surf.area_A), surf.area_A)
        out.append((ch.q, p, ch.E_diel_kcal))
    (q0, p0, e0), (q1, p1, e1) = out
    assert np.abs(q1 - q0).max() < 1e-7
    assert np.abs(p1 - p0).sum() / p0.sum() < 1e-5
    assert e1 == pytest.approx(e0, abs=1e-4)
