import numpy as np
import pytest

from cosmace.surface import build_surface, atomic_numbers
from conftest import map_segments


def test_rebuild_matches_reference_surfaces(vle139):
    """All 139 VLE139 cavities: same segments as the protocol-v5 surfaces the model was evaluated on."""
    for i in range(len(vle139)):
        m = vle139.mol(i)
        s = build_surface(m["Z"], m["coords"])
        assert len(s) == len(m["area_bohr2"]), m["name"]
        j, dmax = map_segments(s.pos_bohr, m["pos_bohr"])
        assert dmax <= 1e-9, (m["name"], dmax)
        assert np.array_equal(s.atom, m["atom"][j]), m["name"]
        # atol: 1 + erf(x) loses digits for nearly buried segments (area ~1e-6 bohr²); measured max |Δ| 8e-14
        np.testing.assert_allclose(s.area_bohr2, m["area_bohr2"][j], rtol=1e-12, atol=1e-12, err_msg=m["name"])
        assert s.area_A2 == pytest.approx(m["ref_area_A2"], rel=1e-12)
        assert s.volume_A3 == pytest.approx(m["ref_volume_A3"], rel=1e-12)


def test_unknown_radius_fails_fast():
    with pytest.raises(ValueError, match="Fe"):
        build_surface(["Fe", "O"], [[0, 0, 0], [1.6, 0, 0]])


def test_symbols():
    assert atomic_numbers(["H", "cl", "BR", 6]).tolist() == [1, 17, 35, 6]
    with pytest.raises(ValueError):
        atomic_numbers(["Xx"])
