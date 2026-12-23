"""MACE-OMol (MACE-omol-0, extra-large) as a frozen feature extractor.

The MACE-OMol model file is NOT part of this package. It is distributed by its authors under the Academic Software
License (ASL), which does not permit commercial use. Download it with `cosmace download-omol` (or
`cosmace.omol.download_omol(accept_license=True)`), or point COSMACE_OMOL_MODEL at an existing copy.
"""
import hashlib
import os
import urllib.request
import warnings
from pathlib import Path

import torch

from . import _compat  # noqa: F401  (before e3nn / mace)

OMOL_FILE = "MACE-omol-0-extra-large-1024.model"
OMOL_URL = "https://github.com/ACEsuit/mace-foundations/releases/download/mace_omol_0/" + OMOL_FILE
OMOL_SHA256 = "9b64b4fd5153ca578c694abc57806d8111050de6ff652e695c9b525bc4d36469"
OMOL_IRREPS = "1024x0e+1024x1o+1024x2e+1024x0e+1024x1o+1024x2e+1024x0e"     # node_feats of its three layers
ASL_NOTICE = ("MACE-OMol is distributed under the Academic Software License (ASL), https://github.com/gabor1/ASL : "
              "based on the GNU Public License, but it does not permit commercial use. By downloading or using it "
              "you accept its terms.")


def cache_dir() -> Path:
    """Same location as mace-torch uses: $XDG_CACHE_HOME/mace or ~/.cache/mace."""
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "mace"


def omol_model_path(path=None) -> Path:
    """Explicit path, else $COSMACE_OMOL_MODEL, else $OMOL_MODEL, else the mace-torch cache."""
    for p in (path, os.environ.get("COSMACE_OMOL_MODEL"), os.environ.get("OMOL_MODEL")):
        if p:
            p = Path(p).expanduser()
            if not p.is_file():
                raise FileNotFoundError(f"MACE-OMol model file {p} does not exist")
            return p
    p = cache_dir() / OMOL_FILE
    if p.is_file():
        return p
    raise FileNotFoundError(f"MACE-OMol model not found ({p}). Run `cosmace download-omol` (ASL licence, "
                            "non-commercial use only) or set COSMACE_OMOL_MODEL to a local copy of " + OMOL_FILE)


def sha256(path, chunk=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def download_omol(dest=None, accept_license=False) -> Path:
    """Download the MACE-OMol model (422 MB) from its authors' release and check its sha256."""
    if not accept_license:
        raise PermissionError(ASL_NOTICE + " Call download_omol(accept_license=True) to proceed.")
    dest = Path(dest) if dest else cache_dir() / OMOL_FILE
    if dest.is_file() and sha256(dest) == OMOL_SHA256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"downloading {OMOL_URL}\n{ASL_NOTICE}")
    urllib.request.urlretrieve(OMOL_URL, tmp)
    got = sha256(tmp)
    if got != OMOL_SHA256:
        tmp.unlink()
        raise RuntimeError(f"downloaded file has sha256 {got}, expected {OMOL_SHA256}")
    os.replace(tmp, dest)
    return dest


_CHECKED = {}


def check_omol_file(path, strict=False):
    """CosMACE was trained on the features of one specific MACE-OMol file; warn (or raise) on another one."""
    path = Path(path)
    key = (str(path.resolve()), path.stat().st_size, path.stat().st_mtime)
    if key not in _CHECKED:
        _CHECKED[key] = sha256(path)
    if _CHECKED[key] != OMOL_SHA256:
        msg = f"MACE-OMol file {path} has sha256 {_CHECKED[key]}, CosMACE expects {OMOL_SHA256}"
        if strict:
            raise ValueError(msg)
        warnings.warn(msg)


def radius_graph(pos, r, block=4096):
    """edge_index (2, E) = [source, target] of every ordered atom pair i != j closer than r (no neighbour cap),
    sorted by target, then source. pos (N, 3)."""
    n = pos.shape[0]
    src, dst = [], []
    for t0 in range(0, n, block):
        t1 = min(n, t0 + block)
        d = torch.cdist(pos[t0:t1], pos, compute_mode="donot_use_mm_for_euclid_dist")
        m = d < r
        i = torch.arange(t0, t1, device=pos.device)
        m[i - t0, i] = False
        t, s = m.nonzero(as_tuple=True)
        src.append(s); dst.append(t + t0)
    return torch.stack([torch.cat(src), torch.cat(dst)])


def load_omol(path, device="cpu"):
    """The full MACE-OMol model (needs mace-torch), float32, eval mode, frozen."""
    from e3nn import o3
    m = torch.load(path, map_location="cpu", weights_only=False)
    m = m.float().eval().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    irreps = "+".join(str(pr.linear.irreps_out) for pr in m.products)
    if str(o3.Irreps(irreps)) != str(o3.Irreps(OMOL_IRREPS)):
        raise ValueError(f"unexpected MACE-OMol feature irreps {irreps}")
    return m


class OmolFeaturizer:
    """Per-atom MACE-OMol node features (N, 19,456): the product-block outputs of its three interaction layers,
    from positions, elements, total charge and spin multiplicity (MACE-OMol's joint charge / spin embedding)."""

    def __init__(self, path=None, device="cpu", strict=False):
        self.path = omol_model_path(path)
        check_omol_file(self.path, strict=strict)
        self.model = load_omol(self.path, device)
        self.z_table = [int(z) for z in self.model.atomic_numbers]
        self.r_max = float(self.model.r_max)
        self._zmap = torch.full((max(self.z_table) + 1,), -1, dtype=torch.long)
        for i, z in enumerate(self.z_table):
            self._zmap[z] = i

    @property
    def device(self):
        return next(self.model.parameters()).device

    def to(self, device):
        self.model.to(device)
        return self

    @torch.no_grad()
    def __call__(self, pos, Z, total_charge, multiplicity=1):
        """pos (N, 3) Å, Z (N,) -> (N, 19456) float32 on the featurizer's device."""
        dev = self.device
        pos = pos.to(dev, torch.float32)
        Z = torch.as_tensor(Z, device=dev).long()
        if int(Z.max()) >= self._zmap.numel() or (self._zmap.to(dev)[Z] < 0).any():
            raise ValueError(f"element(s) {sorted(set(Z.tolist()) - set(self.z_table))} not covered by MACE-OMol")
        idx = self._zmap.to(dev)[Z]
        node_attrs = torch.nn.functional.one_hot(idx, len(self.z_table)).float()
        ei = radius_graph(pos, self.r_max)
        n = pos.shape[0]
        data = dict(positions=pos.clone(), node_attrs=node_attrs, edge_index=ei,
                    shifts=torch.zeros(ei.shape[1], 3, device=dev), unit_shifts=torch.zeros(ei.shape[1], 3, device=dev),
                    cell=torch.zeros(1, 3, 3, device=dev), batch=torch.zeros(n, dtype=torch.long, device=dev),
                    ptr=torch.tensor([0, n], dtype=torch.long, device=dev),
                    head=torch.zeros(1, dtype=torch.long, device=dev),
                    total_charge=torch.tensor([float(total_charge)], dtype=torch.float32, device=dev),
                    total_spin=torch.tensor([float(multiplicity)], dtype=torch.float32, device=dev))
        out = self.model(data, training=False, compute_force=False)
        return out["node_feats"].detach().float()
