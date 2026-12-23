import os
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).resolve().parent / "data"


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="also run the full-VLE139 model tests")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: full-VLE139 model reproduction (minutes on a CPU)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow") or os.environ.get("COSMACE_RUNSLOW"):
        return
    skip = pytest.mark.skip(reason="needs --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


class VLE139:
    """The 139 VLE139 compounds: geometry, ORCA surface (protocol v5) and potential, the release model's potential
    on the same segments (reference prediction of the paper's pipeline; NaN on the 8 segments it did not predict),
    reference results of the original σ chain, and the paper pipeline's per-molecule scores of the release model."""

    def __init__(self, path=DATA / "vle139.npz"):
        d = np.load(path)
        self.d = {k: d[k] for k in d.files}
        self.names = [str(x) for x in self.d["names"]]

    def __len__(self):
        return len(self.names)

    def mol(self, i):
        d = self.d
        a0, a1 = d["atom_ptr"][i], d["atom_ptr"][i + 1]
        s0, s1 = d["seg_ptr"][i], d["seg_ptr"][i + 1]
        return dict(name=self.names[i], Z=d["Z"][a0:a1], coords=d["coords"][a0:a1], charge=int(d["charge"][i]),
                    pos_bohr=d["pos_bohr"][s0:s1], area_bohr2=d["area_bohr2"][s0:s1], atom=d["atom"][s0:s1],
                    V_orca=d["V_orca"][s0:s1], V_ref_model=d["V_ref_model"][s0:s1],
                    ref_profile=d["ref_profile"][i], ref_efix_Eh=float(d["ref_efix_Eh"][i]),
                    ref_area_A2=float(d["ref_area_A2"][i]), ref_volume_A3=float(d["ref_volume_A3"][i]),
                    ref_rmse_model=float(d["ref_rmse_model"][i]),
                    ref_efix_model_kcal=float(d["ref_efix_model_kcal"][i]),
                    ref_efix_orca_kcal=float(d["ref_efix_orca_kcal"][i]))


@pytest.fixture(scope="session")
def vle139():
    return VLE139()


def map_segments(pos_a, pos_b):
    """Index j with pos_b[j] = pos_a (1:1); returns (j, max distance)."""
    from scipy.spatial import cKDTree
    d, j = cKDTree(pos_b).query(pos_a)
    assert len(np.unique(j)) == len(j), "segment map is not 1:1"
    return j, float(d.max())
