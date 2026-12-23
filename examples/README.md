# Examples

Run the files from inside this folder (the results are written next to the inputs; the main README shows how to
download the folder). All need the MACE-OMol model file (`cosmace download-omol --accept-license`, once).

| file | what it is | run |
|---|---|---|
| `water.inp` | input card: water, relaxed with MACE-OMol first | `cosmace run water.inp` |
| `acetate.inp` | input card: acetate anion (charge −1), relaxed first | `cosmace run acetate.inp` |
| `ethanol.xyz` | ethanol coordinates for the `.xyz` route | `cosmace predict ethanol.xyz --optimize` |
| `water_ethanol.py` | Python: profiles of water and ethanol, then ln γ from COSMO-SAC 2002 (the default) | `python water_ethanol.py` |

Each `cosmace` command writes `<name>.json` (σ-profiles, area, volume, dielectric energy, metadata with the time spent),
`<name>.npz` (per-segment arrays) and, after relaxation, `<name>_relaxed.xyz`.

## Expected output

On a laptop CPU (Apple silicon, 4 threads). Other machines can differ in the last digit; the times differ more.

```text
water.inp: 311 segments, area 42.828 Å², volume 25.302 Å³, E_diel -8.5912 kcal/mol, optimized: yes -> water.json, water.npz
acetate.inp: 789 segments, area 90.838 Å², volume 70.408 Å³, E_diel -78.9466 kcal/mol, optimized: yes -> acetate.json, acetate.npz
ethanol.xyz: 837 segments, area 88.904 Å², volume 67.943 Å³, E_diel -6.2260 kcal/mol -> ethanol.json, ethanol.npz
```

`python water_ethanol.py`:

```text
water    area  42.828 Å²  volume  25.302 Å³  E_diel  -8.5912 kcal/mol  time {'mace_omol_relax': 0.954, 'cosmace': 0.138}
ethanol  area  88.904 Å²  volume  67.943 Å³  E_diel  -6.2260 kcal/mol  time {'mace_omol_relax': 4.982, 'cosmace': 0.212}

COSMO-SAC 2002, 298.15 K
x_water = 0.0   ln γ_water =  1.0135   ln γ_ethanol =  0.0000
x_water = 0.5   ln γ_water =  0.4672   ln γ_ethanol =  0.2108
x_water = 1.0   ln γ_water =  0.0000   ln γ_ethanol =  2.3811
```
