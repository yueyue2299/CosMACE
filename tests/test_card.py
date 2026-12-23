import numpy as np
import pytest

from cosmace.card import CardError, read_card

ATOMS = "coords\nO 0 0 0\nend\n"


def write(tmp_path, text):
    f = tmp_path / "m.inp"
    f.write_text(text)
    return f


def test_full_card(tmp_path):
    c = read_card(write(tmp_path, "charge 0\nopt\ncoords\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9279 0.0\nend\n"))
    assert c.elements == ["O", "H", "H"] and c.charge == 0 and c.opt is True
    assert np.allclose(c.coords_A, [[0, 0, 0], [0.9584, 0, 0], [-0.24, 0.9279, 0]])


def test_without_opt(tmp_path):
    assert read_card(write(tmp_path, "charge -1\n" + ATOMS)).opt is False


def test_any_order_mixed_case_comments_blank_lines(tmp_path):
    c = read_card(write(tmp_path, "\n# a comment\nCOORDS   # block\no 0 0 0\ncl 1.0 0 0  # symbol\nCL 1e0 1 0\nEND\n\n"
                                  "OPT\nCharge +1\n"))
    assert c.elements == ["O", "Cl", "Cl"] and c.charge == 1 and c.opt is True
    assert c.coords_A[2].tolist() == [1.0, 1.0, 0.0]


def test_windows_text_file(tmp_path):
    f = tmp_path / "m.inp"
    f.write_bytes(b"\xef\xbb\xbfcharge 0\r\ncoords\r\nO 0 0 0\r\nend\r\n")
    assert read_card(f).elements == ["O"]


@pytest.mark.parametrize("text, line, reason", [
    ("charge 0\nfoo 1\n" + ATOMS, 2, "unknown keyword"),
    ("end\n", 1, "unknown keyword"),
    (ATOMS, None, "charge is required"),
    ("charge\n" + ATOMS, 1, "one integer"),
    ("charge 1.5\n" + ATOMS, 1, "one integer"),
    ("charge 1_0\n" + ATOMS, 1, "one integer"),
    ("charge 0 1\n" + ATOMS, 1, "one integer"),
    ("charge 0\ncharge 0\n" + ATOMS, 2, "repeated"),
    ("charge 0\nopt\nopt\n" + ATOMS, 3, "repeated"),
    ("charge 0\n" + ATOMS + ATOMS, 5, "repeated"),
    ("charge 0\nopt yes\n" + ATOMS, 2, "takes no argument"),
    ("charge 0\ncoords x\nO 0 0 0\nend\n", 2, "takes no argument"),
    ("charge 0\n", None, "no coords block"),
    ("charge 0\ncoords\nO 0 0 0\n", None, "no end"),
    ("charge 0\ncoords\nend\n", 3, "no atoms"),
    ("charge 0\ncoords\nO 0 0\nend\n", 3, "4 fields"),
    ("charge 0\ncoords\nO 0 0 0 0\nend\n", 3, "4 fields"),
    ("charge 0\ncoords\nXx 0 0 0\nend\n", 3, "unknown element"),
    ("charge 0\ncoords\n8 0 0 0\nend\n", 3, "unknown element"),
    ("charge 0\ncoords\nO a 0 0\nend\n", 3, "finite number"),
    ("charge 0\ncoords\nO nan 0 0\nend\n", 3, "finite number"),
    ("charge 0\ncoords\nO 0 inf 0\nend\n", 3, "finite number"),
    ("charge 0\ncoords\nO 0 0 1_0\nend\n", 3, "finite number"),
])
def test_errors_name_the_line(tmp_path, text, line, reason):
    f = write(tmp_path, text)
    with pytest.raises(CardError) as e:
        read_card(f)
    start = f"{f}:{line}: " if line else f"{f}: "
    assert str(e.value).startswith(start) and reason in str(e.value)[len(start):]


def test_missing_file(tmp_path):
    with pytest.raises(CardError, match="cannot read"):
        read_card(tmp_path / "none.inp")
