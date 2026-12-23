"""The package, with the released weights, reproduces numbers of the CosMACE paper on the 139 VLE139 compounds.

References (in tests/data/vle139.npz, written by the paper's own scoring pipeline for the same weights):
  ref_rmse_model       potential error against DFT per molecule: area-weighted RMS of V(CosMACE) − V(DFT) after
                       removing the area-weighted mean (the paper's "rmse"); summary over the 139 compounds:
                       mean 0.0045975 V, median 0.0041456 V
  ref_efix_model_kcal  Gauss-corrected dielectric energy ½ Σ V q from the CosMACE potential (kcal/mol);
  ref_efix_orca_kcal   the same from the DFT potential; mean |difference| over the VLE set = 0.01993 kcal/mol
                       (Extended Data Fig. 4, "VLE set 0.020")
The paper's pipeline scored cavities built with an earlier ζ table; this package builds the cavities with ORCA's own
values, which changes segment areas by ≤ 6e-4 of the mean segment area and, for 18 compounds, adds or removes one or
two segments (these cavities match ORCA's segments 1:1; the scored ones took the DFT potential of those segments from
the nearest ORCA segment). Tolerances (fixed before the first run): per-molecule rmse 1e-3 relative where
the segment count is unchanged, 5e-2 relative where it changed; mean and median within 1e-5 V; dielectric energy per
molecule within 2e-3 kcal/mol of the paper's value, mean |error| within 5e-4 kcal/mol of 0.01993.
"""
import numpy as np
import pytest
import torch

from cosmace.model import load_cosmace
from cosmace.solver import solve
from cosmace.surface import build_surface
from conftest import map_segments

HARTREE_KCAL = 627.5094740631
PAPER_RMSE_MEAN, PAPER_RMSE_MEDIAN = 0.004597523347839921, 0.004145551886294394      # V, 139 compounds
PAPER_EDIEL_MAE = 0.01992782973146668                                                 # kcal/mol, 139 compounds
CHANGED = {"vle0041", "vle0138", "vle0153", "vle0202", "vle0303", "vle0504", "vle1041", "vle1076", "vle1102",
           "vle1104", "vle1183", "vle1351", "vle1442", "vle1542", "vle1682", "vle1712", "vle1741", "vle2630"}
SUBSET = [0, 1, 7, 23, 42, 61, 80, 99, 118, 138]


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    return load_cosmace("cpu")


def _scores(model, m):
    """Own cavity, CosMACE potential and DFT potential on it -> (rmse [V], E_diel CosMACE, E_diel DFT [kcal/mol])."""
    s = build_surface(m["Z"], m["coords"])
    j, _ = map_segments(s.pos_bohr, m["pos_bohr"])
    V_dft = m["V_orca"][j]
    V = model(m["Z"], m["coords"], m["charge"], s.pos_A).numpy().astype(float)
    w = s.area_A / s.area_A.sum()
    d = (V - V_dft) - w @ (V - V_dft)
    rmse = float(np.sqrt(w @ (d * d)))
    e_model = solve(s, V, m["charge"]).E_diel_Eh * HARTREE_KCAL
    e_dft = solve(s, V_dft, m["charge"]).E_diel_Eh * HARTREE_KCAL
    return rmse, e_model, e_dft


def _check_molecule(m, rmse, e_model, e_dft):
    tol = 5e-2 if m["name"] in CHANGED else 1e-3
    assert rmse == pytest.approx(m["ref_rmse_model"], rel=tol), m["name"]
    assert abs(e_model - m["ref_efix_model_kcal"]) <= 2e-3, (m["name"], e_model, m["ref_efix_model_kcal"])
    assert abs(e_dft - m["ref_efix_orca_kcal"]) <= 2e-3, (m["name"], e_dft, m["ref_efix_orca_kcal"])


def test_reference_scores_are_the_papers(vle139):
    """The stored per-molecule scores give the paper's summary numbers."""
    r = np.array([vle139.mol(i)["ref_rmse_model"] for i in range(len(vle139))])
    e = np.array([abs(vle139.mol(i)["ref_efix_model_kcal"] - vle139.mol(i)["ref_efix_orca_kcal"])
                  for i in range(len(vle139))])
    assert len(r) == 139
    assert r.mean() == pytest.approx(PAPER_RMSE_MEAN, rel=1e-12) and np.median(r) == pytest.approx(PAPER_RMSE_MEDIAN,
                                                                                                    rel=1e-12)
    assert e.mean() == pytest.approx(PAPER_EDIEL_MAE, rel=1e-9) and round(e.mean(), 3) == 0.020


def test_paper_scores_subset(model, vle139):
    for i in SUBSET:
        m = vle139.mol(i)
        _check_molecule(m, *_scores(model, m))


@pytest.mark.slow
def test_paper_scores_all_vle139(model, vle139):
    """All 139 compounds: per-molecule scores and the paper's VLE-set summary (potential rmse, E_diel error)."""
    R, E = [], []
    for i in range(len(vle139)):
        m = vle139.mol(i)
        rmse, e_model, e_dft = _scores(model, m)
        _check_molecule(m, rmse, e_model, e_dft)
        R.append(rmse); E.append(abs(e_model - e_dft))
    assert abs(np.mean(R) - PAPER_RMSE_MEAN) <= 1e-5 and abs(np.median(R) - PAPER_RMSE_MEDIAN) <= 1e-5
    assert abs(np.mean(E) - PAPER_EDIEL_MAE) <= 5e-4
