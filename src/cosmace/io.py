import json
from pathlib import Path

import numpy as np


def read_xyz(path):
    """(elements, coords Å, comment line) of the first structure in an .xyz file."""
    lines = Path(path).read_text().splitlines()
    n = int(lines[0].split()[0])
    el, xyz = [], []
    for ln in lines[2:2 + n]:
        t = ln.split()
        el.append(t[0])
        xyz.append([float(v) for v in t[1:4]])
    if len(el) != n:
        raise ValueError(f"{path}: expected {n} atoms, found {len(el)}")
    return el, np.array(xyz), lines[1] if len(lines) > 1 else ""


def write_xyz(path, elements, coords, comment=""):
    with open(path, "w") as f:
        f.write(f"{len(elements)}\n{comment}\n")
        for e, (x, y, z) in zip(elements, coords):
            f.write(f"{e:2s} {x:16.10f} {y:16.10f} {z:16.10f}\n")


def _json_text(obj, ind=0):
    """JSON with every list of numbers on one line (indent 1 per level)."""
    pad = " " * ind
    if isinstance(obj, dict) and obj:
        body = ",\n".join(f"{pad} {json.dumps(k, ensure_ascii=False)}: {_json_text(v, ind + 1)}" for k, v in obj.items())
        return "{\n" + body + "\n" + pad + "}"
    if isinstance(obj, list) and any(isinstance(x, (list, dict)) for x in obj):
        body = ",\n".join(f"{pad} {_json_text(x, ind + 1)}" for x in obj)
        return "[\n" + body + "\n" + pad + "]"
    return json.dumps(obj, ensure_ascii=False)


def save_result(result, prefix):
    """prefix.json (summary: profile, area, volume, dielectric energy, metadata) and prefix.npz (segment arrays)."""
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{prefix}.json").write_text(_json_text(result.summary()) + "\n", encoding="utf-8")
    s = result.surface
    np.savez(f"{prefix}.npz", elements=np.array(result.elements), coords_A=result.coords_A, charge=result.charge,
             segment_pos_A=s.pos_A, segment_area_A2=s.area_A, segment_atom=s.atom, V_volt=result.V, q=result.q,
             sigma=result.sigma, sigma_avg=result.sigma_avg, sigma_grid=result.sigma_grid, profile_A2=result.profile,
             **{"profile_" + k.replace(" ", "_") + "_A2": v for k, v in result.profiles.items()})
    return Path(f"{prefix}.json"), Path(f"{prefix}.npz")
