import numpy as np
import pytest

from cosmace.sigma import average_sigma, sigma_grid, sigma_profile
from cosmace.surface import build_surface


def test_profile_conserves_area_and_interpolates():
    bins = sigma_grid()
    assert len(bins) == 101 and bins[0] == -0.05 and bins[-1] == 0.05
    s = np.array([0.0105, -0.02, 0.0])
    a = np.array([2.0, 1.0, 0.5])
    _, p, nout = sigma_profile(s, a)
    assert nout == 0 and p.sum() == pytest.approx(a.sum(), rel=1e-14)
    assert p[60] == pytest.approx(1.0, rel=1e-9) and p[61] == pytest.approx(1.0, rel=1e-9)   # 0.0105: half / half
    assert p[30] == pytest.approx(1.0) and p[50] == pytest.approx(0.5)


def test_out_of_grid_area_goes_to_edges():
    _, p, nout = sigma_profile(np.array([-0.07, 0.051, 0.05, 0.02]), np.array([1.0, 2.0, 4.0, 8.0]))
    assert nout == 3
    assert p[0] == 1.0 and p[100] == 6.0 and p.sum() == pytest.approx(15.0)
    assert (p >= -1e-12).all()          # a σ exactly on a grid point splits as (1, ±1e-14) by rounding


def test_sparse_average_equals_dense():
    xyz = np.array([[0.0, 0.0, 0.0], [1.43, 0.0, 0.0], [-0.39, 0.92, 0.0], [-0.36, -0.51, 0.89],
                    [-0.36, -0.51, -0.89], [1.75, 0.89, 0.0]])
    s = build_surface(["C", "O", "H", "H", "H", "H"], xyz)
    rng = np.random.default_rng(0)
    sig = rng.normal(0, 0.01, len(s))
    pos, area = s.pos_A, s.area_A
    ru2 = area / np.pi
    rv2 = 5.962593 / np.pi
    d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    w = (ru2[None, :] * rv2 / (ru2[None, :] + rv2)) * np.exp(-3.571064 * d2 / (ru2[None, :] + rv2))
    dense = (w @ sig) / w.sum(1)
    assert np.abs(average_sigma(pos, area, sig) - dense).max() < 1e-13
