import numpy as np
import pytest

from cosmace.constants import HART2V
from cosmace.sigma import average_sigma, sigma_profile
from cosmace.solver import CG_RTOL, CG_RTOL_TURBO, solve
from cosmace.surface import build_surface
from conftest import map_segments


def _chain(s, V, charge=0, method="lu", **kw):
    ch = solve(s, V, charge, method=method, **kw)
    area = s.area_A
    _, prf, nout = sigma_profile(average_sigma(s.pos_A, area, ch.q / area), area)
    return ch, prf, nout


def test_dft_potential_to_profile_matches_reference(vle139):
    """DFT (ORCA) potential -> screening charges -> σ-profile and dielectric energy, all 139 VLE139 compounds,
    against the reference implementation of the chain."""
    for i in range(len(vle139)):
        m = vle139.mol(i)
        s = build_surface(m["Z"], m["coords"])
        j, _ = map_segments(s.pos_bohr, m["pos_bohr"])
        ch, prf, nout = _chain(s, m["V_orca"][j], m["charge"])
        assert nout == 0
        np.testing.assert_allclose(prf, m["ref_profile"], rtol=0, atol=1e-9, err_msg=m["name"])
        assert ch.E_diel_Eh == pytest.approx(m["ref_efix_Eh"], rel=1e-9), m["name"]
        assert abs(ch.q.sum() + m["charge"]) < 1e-10


@pytest.mark.parametrize("i", [0, 23, 61, 99, 138])
def test_cg_matches_lu(vle139, i):
    m = vle139.mol(i)
    s = build_surface(m["Z"], m["coords"])
    j, _ = map_segments(s.pos_bohr, m["pos_bohr"])
    lu, p_lu, _ = _chain(s, m["V_orca"][j], method="lu")
    cg, p_cg, _ = _chain(s, m["V_orca"][j], method="cg", rtol=1e-12)
    assert np.abs(cg.q - lu.q).max() <= 1e-8
    assert np.abs(p_cg - p_lu).max() <= 1e-7
    assert cg.E_diel_Eh == pytest.approx(lu.E_diel_Eh, rel=1e-8)


def test_cg_tolerances():
    assert CG_RTOL == 1e-10 and CG_RTOL_TURBO == 1e-6
    import inspect
    assert inspect.signature(solve).parameters["rtol"].default == CG_RTOL


@pytest.mark.parametrize("i", [0, 23, 61, 99, 138])
def test_turbo_cg_close_to_lu(vle139, i):
    """turbo (CG stopped at 1e-6): σ-profile within relative L1 1e-4 of the exact solution, E_diel within
    0.01 kcal/mol, in fewer iterations than the default 1e-10."""
    m = vle139.mol(i)
    s = build_surface(m["Z"], m["coords"])
    j, _ = map_segments(s.pos_bohr, m["pos_bohr"])
    V = m["V_orca"][j]
    lu, p_lu, _ = _chain(s, V, m["charge"], method="lu")
    fast, p_fast, _ = _chain(s, V, m["charge"], method="cg", rtol=CG_RTOL_TURBO)
    full = solve(s, V, m["charge"], method="cg")
    assert np.abs(p_fast - p_lu).sum() / p_lu.sum() <= 1e-4, m["name"]
    assert fast.E_diel_kcal == pytest.approx(lu.E_diel_kcal, abs=0.01)
    assert 0 < fast.iterations < full.iterations


@pytest.mark.parametrize("charge", [0, 1, -1, 2])
def test_offset_invariance_and_total_charge(vle139, charge):
    """q and E_diel do not change when a constant is added to V, for any total charge; Σq = −charge."""
    m = vle139.mol(7)
    s = build_surface(m["Z"], m["coords"])
    j, _ = map_segments(s.pos_bohr, m["pos_bohr"])
    V = m["V_orca"][j]
    a = solve(s, V, charge)
    b = solve(s, V + 7.0, charge)
    assert np.abs(a.q - b.q).max() <= 1e-10
    assert b.E_diel_Eh == pytest.approx(a.E_diel_Eh, rel=1e-10, abs=1e-12)
    assert a.q.sum() == pytest.approx(-charge, abs=1e-10)
    # raw charges move with the offset, the correction absorbs it exactly
    assert abs(a.q_raw.sum() - b.q_raw.sum()) > 1e-3
    assert b.c - a.c == pytest.approx(-7.0 / HART2V, rel=1e-9)


def test_neutral_dielectric_energy_is_half_phi_q(vle139):
    m = vle139.mol(3)
    s = build_surface(m["Z"], m["coords"])
    j, _ = map_segments(s.pos_bohr, m["pos_bohr"])
    ch = solve(s, m["V_orca"][j], 0)
    assert ch.E_diel_Eh == pytest.approx(0.5 * (m["V_orca"][j] / HART2V) @ ch.q, rel=1e-12)
    assert ch.E_diel_Eh < 0
