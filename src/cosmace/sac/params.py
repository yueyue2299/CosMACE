"""The COSMO-SAC parameter sets fitted on COSMO protocol v5 surfaces (DFT surfaces; CosMACE surfaces use them as is)."""
import json
from importlib import resources

PARAMETER_SETS = {"2002": "cosmosac2002_v5.json", "2010": "cosmosac2010_v2.json",
                  "DHB": "cosmosac_dhb_v2.json"}


def load_params(name="2002") -> dict:
    """Full record of one parameter set: values, equations, conventions, what it was fitted to."""
    if name not in PARAMETER_SETS:
        raise KeyError(f"{name!r}: one of {list(PARAMETER_SETS)}")
    return json.loads(resources.files("cosmace").joinpath("data", "params", PARAMETER_SETS[name]).read_text())
