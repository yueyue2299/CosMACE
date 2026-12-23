import hashlib
from importlib import resources

import torch

from cosmace.model import WEIGHTS_FILE, WEIGHTS_SHA256, CosMACE


def test_weights_file_and_format():
    p = resources.files("cosmace").joinpath("data", WEIGHTS_FILE)
    raw = p.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == WEIGHTS_SHA256
    with resources.as_file(p) as f:
        obj = torch.load(f, map_location="cpu", weights_only=True)      # plain tensors + JSON values only
    assert obj["format"] == "cosmace-weights/1" and obj["model"] == "CosMACE" and WEIGHTS_FILE == "cosmace.pt"
    m = CosMACE(obj["config"])
    missing, unexpected = m.load_state_dict(obj["state_dict"], strict=False)
    assert not missing and not unexpected
    n_train = sum(v.numel() for k, v in obj["state_dict"].items()
                  if k in dict(m.named_parameters()))
    assert n_train == 642_042                   # trainable parameters of the released model (incl. the projection)
    assert obj["config"]["omol_sha256"].startswith("9b64b4fd")
    assert obj["config"]["cutoff"] == 5.0                   # short-range (probe) cutoff r_c of the released model
    assert obj["config"]["r_max"] == 6.0                    # adapter graph cutoff, unchanged


def test_tsac_weights_format():
    with resources.as_file(resources.files("cosmace").joinpath("data", "tsac-orca-1.0.pt")) as f:
        obj = torch.load(f, map_location="cpu", weights_only=True)
    assert obj["format"] == "tsac-weights/1" and len(obj["heads"]) == 10
    assert all(h.keys() == obj["heads"][0].keys() for h in obj["heads"])
