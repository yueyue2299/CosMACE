"""Input card of `cosmace run`: the charge and coordinates of one molecule, optionally relaxed first.

    charge 0
    opt                     # relax with MACE-OMol first (optional)
    coords
    O   0.0000  0.0000  0.0000
    H   0.9584  0.0000  0.0000
    H  -0.2400  0.9279  0.0000
    end

Coordinates in Å. Keywords and element symbols ignore case, # starts a comment, the items come in any order.
"""
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .surface import SYM2Z


class CardError(ValueError):
    """The message starts with <path>:<line>: or, when no single line is at fault, <path>:."""


@dataclass
class Card:
    elements: list
    coords_A: np.ndarray
    charge: int
    opt: bool


def _coordinate(s):
    try:
        x = float(s)
    except ValueError:
        x = math.nan
    if "_" in s or not math.isfinite(x):
        raise ValueError(f"coordinate '{s}' is not a finite number")
    return x


def _atom(tok):
    if len(tok) != 4:
        raise ValueError(f"an atom line needs 4 fields (element x y z), found {len(tok)}")
    symbol = tok[0].capitalize()
    if symbol not in SYM2Z:
        raise ValueError(f"unknown element symbol '{tok[0]}'")
    return symbol, [_coordinate(s) for s in tok[1:]]


def read_card(path):
    """The Card in the file at path; CardError on anything that cannot be read without guessing."""
    def error(message, line=None):
        return CardError(f"{path}:{line}: {message}" if line else f"{path}: {message}")

    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        raise error(f"cannot read the card ({e})")
    seen, elements, coords, charge, in_block = {}, [], [], None, False
    for no, line in enumerate(lines, 1):
        tok = line.split("#", 1)[0].split()
        if not tok:
            continue
        if in_block:
            if len(tok) == 1 and tok[0].lower() == "end":
                if not elements:
                    raise error("the coords block has no atoms", no)
                in_block = False
                continue
            try:
                symbol, xyz = _atom(tok)
            except ValueError as e:
                raise error(e, no)
            elements.append(symbol)
            coords.append(xyz)
            continue
        key = tok[0].lower()
        if key not in ("charge", "opt", "coords"):
            raise error(f"unknown keyword '{tok[0]}'", no)
        if key in seen:
            raise error(f"'{key}' repeated (first on line {seen[key]})", no)
        seen[key] = no
        if key == "charge":
            if len(tok) != 2 or not re.fullmatch(r"[+-]?[0-9]+", tok[1]):
                raise error("charge needs one integer, for example: charge -1", no)
            charge = int(tok[1])
        elif len(tok) > 1:
            raise error(f"'{key}' takes no argument", no)
        elif key == "coords":
            in_block = True
    if in_block:
        raise error("the coords block has no end")
    if "charge" not in seen:
        raise error("charge is required, for example: charge 0")
    if "coords" not in seen:
        raise error("no coords block")
    return Card(elements, np.array(coords), charge, "opt" in seen)
