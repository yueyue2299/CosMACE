"""Water + ethanol at 298.15 K: σ-profiles from CosMACE, activity coefficients from COSMO-SAC (2002, the default).

Run:  python water_ethanol.py   (about 10 s on a laptop CPU, most of it loading MACE-OMol)
"""
import contextlib
import io
import warnings
from pathlib import Path

warnings.simplefilter("ignore")              # notices of torch and mace; our own warnings are in r.meta["warnings"]

import cosmace  # noqa: E402
from cosmace.io import read_xyz  # noqa: E402
from cosmace.sac import COSMOSAC  # noqa: E402

WATER = (["O", "H", "H"], [[0.0, 0.0, 0.0], [0.9584, 0.0, 0.0], [-0.24, 0.9279, 0.0]])
ethanol = read_xyz(Path(__file__).with_name("ethanol.xyz"))[:2]          # elements, coordinates

with contextlib.redirect_stdout(io.StringIO()):     # mace prints a line when it loads the model
    r1 = cosmace.predict(*WATER, charge=0, optimize=True)
    r2 = cosmace.predict(*ethanol, charge=0, optimize=True)
for name, r in (("water", r1), ("ethanol", r2)):
    print(f"{name:8s} area {r.area_A2:7.3f} Å²  volume {r.volume_A3:7.3f} Å³  E_diel {r.E_diel_kcal:8.4f} kcal/mol  "
          f"time {r.meta['time_s']}")
    for w in r.meta["warnings"]:
        print("  WARNING:", w)

# COSMOSAC() is COSMO-SAC 2002 and takes r.profile. Other models: TSAC() (from cosmace.sac) with r.profile,
# COSMOSAC("2010") with r.profiles["2010"], COSMOSAC("DHB") with r.profiles["DHB"].
m = COSMOSAC()
T = 298.15
AV1, AV2 = (r1.area_A2, r1.volume_A3), (r2.area_A2, r2.volume_A3)
print(f"\nCOSMO-SAC 2002, {T} K")
for x1 in (0.0, 0.5, 1.0):
    g1, g2 = m.lngamma(r1.profile, r2.profile, AV1, AV2, T, x1)
    print(f"x_water = {x1:3.1f}   ln γ_water = {float(g1):7.4f}   ln γ_ethanol = {float(g2):7.4f}")
