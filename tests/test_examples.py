"""The files in examples/ stay readable by the package (skipped when the tests run outside a clone)."""
import py_compile
from pathlib import Path

import pytest

from cosmace.card import read_card
from cosmace.io import read_xyz

EX = Path(__file__).resolve().parents[1] / "examples"
pytestmark = pytest.mark.skipif(not EX.is_dir(), reason="examples/ is not next to tests/")


def test_cards():
    cards = {p.stem: read_card(p) for p in sorted(EX.glob("*.inp"))}
    assert {k: (len(c.elements), c.charge, c.opt) for k, c in cards.items()} == {"acetate": (7, -1, True),
                                                                                "water": (3, 0, True)}


def test_xyz_and_script():
    el, xyz, _ = read_xyz(EX / "ethanol.xyz")
    assert el.count("C") == 2 and xyz.shape == (9, 3)
    py_compile.compile(str(EX / "water_ethanol.py"), doraise=True)
