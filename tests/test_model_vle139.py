"""The released model reproduces its reference predictions on the 139 VLE139 compounds.

Reference = the potential the paper's pipeline computed with the same weights (training code, GPU, float32) when the
model was scored, on the cavity points it was scored on. 8 of the 171,200 segments of the present cavities (1:1 with
ORCA's segments) were not on those cavities and have no reference (NaN). Tolerance: max |ΔV| <= 2e-4 V and
RMS <= 2e-5 V over all segments on a CPU; the model's own error against DFT on these molecules is ~4e-3 V (rmse).
"""
import numpy as np
import pytest
import torch

from cosmace.constants import BOHR
from cosmace.model import load_cosmace
from cosmace.surface import build_surface
from conftest import map_segments

MAX_DV, RMS_DV = 2e-4, 2e-5
SUBSET = [0, 1, 7, 23, 42, 61, 80, 99, 118, 138]


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    return load_cosmace("cpu")


def _dv(model, m, points_A):
    V = model(m["Z"], m["coords"], m["charge"], points_A).numpy().astype(float)
    return V


def _check(dv):
    dv = np.concatenate(dv)
    dv = dv[~np.isnan(dv)]                      # segments without a reference prediction
    assert np.isfinite(dv).all()
    assert np.abs(dv).max() <= MAX_DV, np.abs(dv).max()
    assert np.sqrt(np.mean(dv ** 2)) <= RMS_DV, np.sqrt(np.mean(dv ** 2))


def test_reference_potential_subset(model, vle139):
    dv = []
    for i in SUBSET:
        m = vle139.mol(i)
        dv.append(_dv(model, m, m["pos_bohr"] * BOHR) - m["V_ref_model"])
    _check(dv)


@pytest.mark.slow
def test_reference_potential_all_vle139(model, vle139):
    dv = []
    for i in range(len(vle139)):
        m = vle139.mol(i)
        dv.append(_dv(model, m, m["pos_bohr"] * BOHR) - m["V_ref_model"])
    _check(dv)
    assert sum(len(x) for x in dv) == 171200 and int(sum(np.isnan(x).sum() for x in dv)) == 8


def test_rebuilt_surface_gives_same_potential(model, vle139):
    """Own surface (own segment order) -> same V as the reference, mapped by position."""
    dv = []
    for i in SUBSET[:5]:
        m = vle139.mol(i)
        s = build_surface(m["Z"], m["coords"])
        j, _ = map_segments(s.pos_bohr, m["pos_bohr"])
        dv.append(_dv(model, m, s.pos_A) - m["V_ref_model"][j])
    _check(dv)


AMMONIUM = (np.array([7, 1, 1, 1, 1]),
            np.array([[0.0, 0.0, 0.0], [0.593, 0.593, 0.593], [-0.593, -0.593, 0.593], [-0.593, 0.593, -0.593],
                      [0.593, -0.593, -0.593]]))


@pytest.mark.parametrize("charge,mol", [(0, 0), (1, "NH4+")])
def test_charge_conservation_and_translation(model, vle139, charge, mol):
    """Latent charges sum to the total charge; a rigid translation leaves V unchanged."""
    if mol == "NH4+":
        Z, xyz = AMMONIUM
    else:
        m = vle139.mol(mol); Z, xyz = m["Z"], m["coords"]
    pts = build_surface(Z, xyz).pos_A
    pos = torch.tensor(xyz, dtype=torch.float32)
    _, q, _, _ = model.encode(model.featurizer(pos, Z, charge), pos, charge)
    assert abs(float(q.sum()) - charge) < 1e-5
    V0 = model(Z, xyz, charge, pts).numpy()
    V1 = model(Z, xyz + 3.7, charge, pts + 3.7).numpy()
    assert np.isfinite(V0).all() and np.abs(V0 - V1).max() < 1e-4


def test_input_checks(model):
    with pytest.raises(ValueError, match="odd number of electrons"):
        model.check_inputs([6, 1, 1, 1], 0)                # methyl radical
    with pytest.raises(ValueError, match="not in the training data"):
        model.check_inputs([31, 1, 1, 1], 0)               # GaH3: Ga has a cavity radius but was not trained
    model.check_inputs([31, 1, 1, 1], 0, allow_untrained_elements=True)
    with pytest.raises(ValueError, match="integer"):
        model.check_inputs([8, 1, 1], 0.5)
    assert model.config["atomic_numbers"] == [1, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 19, 20, 33, 34,
                                              35, 51, 53]
