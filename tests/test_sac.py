"""COSMO-SAC 2002 and tSAC binary activity coefficients against reference values of the original implementations,
on DFT (protocol v5) σ-profiles of VLE139 compounds (12 binaries x 3 state points)."""
import math

import numpy as np
import pytest

from cosmace.sac import COSMOSAC2002, TSAC, load_params
from conftest import DATA


@pytest.fixture(scope="module")
def ref(vle139):
    d = np.load(DATA / "vle139_sac.npz")
    return {k: d[k] for k in d.files}


def _args(vle139, i, j):
    a, b = vle139.mol(int(i)), vle139.mol(int(j))
    return a["ref_profile"], b["ref_profile"], (a["ref_area_A2"], a["ref_volume_A3"]), (b["ref_area_A2"], b["ref_volume_A3"])


@pytest.mark.parametrize("model,key", [(COSMOSAC2002, "lngamma_2002v5"), (TSAC, "lngamma_tsac")])
def test_binary_lngamma_matches_reference(vle139, ref, model, key):
    m = model()
    got = np.array([[m.lngamma(*_args(vle139, i, j), T, x) for T, x in zip(ref["T"][n], ref["x1"][n])]
                    for n, (i, j) in enumerate(ref["pairs"])])
    assert np.abs(got - ref[key]).max() <= 1e-6, np.abs(got - ref[key]).max()


def test_pure_component_limit(vle139):
    m = COSMOSAC2002()
    p1, p2, av1, av2 = _args(vle139, 3, 40)
    g1, _ = m.lngamma(p1, p2, av1, av2, 300.0, 1.0)
    assert abs(g1) < 1e-8


def test_tsac_refuses_profiles_outside_its_grid():
    t = TSAC()
    p = np.zeros(101); p[50] = 10.0; p[90] = 1.0                # 9 % of the area at σ = +0.04
    with pytest.raises(ValueError, match="outside"):
        t.cut(p)


def test_parameter_records():
    p = load_params("2002")["parameters"]
    assert p == {"a_eff_A2": 5.962593, "a_hb_A2": 19.086278, "f_pol": 0.6932, "sigma_hb": 0.0084}
    p10 = load_params("2010")["parameters"]
    assert p10["A_ES"] == pytest.approx(5070.541392338455, rel=1e-15) and p10["sigma_0"] == 0.007
    assert p10["B_ES"] == pytest.approx(119467025.74488634, rel=1e-15)
    assert (p10["C_OH_OH"], p10["C_OT_OT"], p10["C_OH_OT"]) == (2968.9947966418454, 1045.1336564505693,
                                                                2436.0669504356756)
    pd = load_params("DHB")["parameters"]
    assert (pd["C_hb"], pd["sigma_hb"], pd["R_cut_A"]) == (43782.08330454326, 0.007553201541030519, 1.61)
    for name in ("2002", "2010", "DHB"):
        rec = load_params(name)
        assert rec["parameters"]["a_eff_A2"] == 5.962593 and "fitted_to" in rec and "surfaces" in rec
    K = 1.07 * math.sqrt(4 * math.pi) * 332.06
    assert load_params("2002")["derived"]["c_es"] == pytest.approx(0.6932 * K * 5.962593 ** 1.5, rel=1e-14)


# ---------------------------------------------------------------------------- COSMO-SAC 2010 and DHB
from cosmace.sac import COSMOSAC, sac_profiles                                   # noqa: E402
from cosmace.sigma import average_sigma                                          # noqa: E402
from cosmace.solver import solve                                                 # noqa: E402
from cosmace.surface import SYMBOLS, build_surface                               # noqa: E402
from conftest import map_segments                                                # noqa: E402


@pytest.fixture(scope="module")
def ref_hb():
    d = np.load(DATA / "vle139_sac_hb.npz")
    return {k: d[k] for k in d.files}


def test_hbond_profiles_match_reference(vle139, ref_hb):
    """DFT potential -> σ̄ -> 2010 (3 levels) and DHB (2 levels) profiles of all 139 compounds, against the reference
    implementation of the H-bond typing (atom codes, VSEPR centres, R_cut 1.61 Å, P_HB damping)."""
    for i in range(len(vle139)):
        m = vle139.mol(i)
        s = build_surface(m["Z"], m["coords"])
        j, _ = map_segments(s.pos_bohr, m["pos_bohr"])
        q = solve(s, m["V_orca"][j], m["charge"]).q
        sa = average_sigma(s.pos_A, s.area_A, q / s.area_A)
        p = sac_profiles([SYMBOLS[z] for z in m["Z"]], m["coords"], s.pos_A, s.area_A, s.atom, sa)
        np.testing.assert_allclose(p["2002"], m["ref_profile"], rtol=0, atol=1e-9, err_msg=m["name"])
        np.testing.assert_allclose(p["2010"], ref_hb["profile_2010"][i], rtol=0, atol=1e-9, err_msg=m["name"])
        np.testing.assert_allclose(p["DHB"], ref_hb["profile_dhb"][i], rtol=0, atol=1e-9, err_msg=m["name"])


@pytest.mark.parametrize("name,key,pkey", [("2010", "lngamma_2010v2", "profile_2010"),
                                           ("DHB", "lngamma_dhbv2", "profile_dhb")])
def test_hbond_models_lngamma_match_reference(vle139, ref, ref_hb, name, key, pkey):
    m = COSMOSAC(name)
    got = []
    for n, (i, j) in enumerate(ref["pairs"]):
        a, b = vle139.mol(int(i)), vle139.mol(int(j))
        got.append([m.lngamma(ref_hb[pkey][i], ref_hb[pkey][j], (a["ref_area_A2"], a["ref_volume_A3"]),
                              (b["ref_area_A2"], b["ref_volume_A3"]), T, x) for T, x in zip(ref["T"][n], ref["x1"][n])])
    assert np.abs(np.array(got) - ref_hb[key]).max() <= 1e-6, np.abs(np.array(got) - ref_hb[key]).max()


def test_typing_rules():
    from cosmace.sac.typing import codes_2010, codes_dhb, hbc_points, neighbours
    el = ["O", "H", "H"]
    xyz = np.array([[0.0, 0.0, 0.0], [0.9584, 0.0, 0.0], [-0.24, 0.9279, 0.0]])
    nb = neighbours(el, xyz)
    assert codes_2010(el, nb).tolist() == [-5, 5, 5]                     # water: OH type
    pts, far, codes = hbc_points(el, xyz, nb, codes_dhb(el, nb))
    assert codes.tolist() == [-1, 2, 2] and len(pts[0]) == 2 and not far.any()   # two sp3 lone-pair centres
    with pytest.raises(ValueError, match="covalent radius"):
        neighbours(["Li", "F"], [[0, 0, 0], [1.6, 0, 0]])
