# CosMACE

CosMACE predicts the electrostatic potential on the COSMO cavity of a molecule from its geometry, using a small
equivariant network on frozen [MACE-OMol](https://github.com/ACEsuit/mace-foundations) features. Screening charges,
σ-profile, cavity area and volume and the dielectric energy then follow exactly, as they would from a DFT potential
(COSMO protocol v5: ORCA 6 C-PCM, ωB97M-V/def2-TZVP, SwIG cavity, radius table v5). No semi-empirical calculation is
needed at any stage.

The released model is the model of the CosMACE paper. See [MODEL_CARD.md](MODEL_CARD.md) for training data,
accuracy, cost and limitations.
The package also contains COSMO-SAC 2002, 2010 and DHB with their parameter sets fitted on protocol-v5 surfaces,
and the tSAC activity-coefficient model.

## Try it in the browser

**[CosMACE web app](https://huggingface.co/spaces/stlin/cosmace)** (Hugging Face): enter a SMILES or a common name to
see the σ-surface and σ-profile, or two or more components for activity coefficients and NRTL parameters. Nothing to
install. Up to 60 atoms, for academic, non-commercial use only, because it runs MACE-OMol.

## Install

Python ≥ 3.10. Install into a new environment (conda shown; any virtual environment works). PyTorch and the other
dependencies come with it, so the first install takes several minutes:

```bash
conda create -n cosmace python=3.11 -y
conda activate cosmace
pip install git+https://github.com/yueyue2299/CosMACE.git
```

CosMACE needs the MACE-OMol model file (422 MB). It is **not** part of this package: its authors distribute it under
the Academic Software License (ASL, non-commercial use only). Download it once (to `~/.cache/mace/`, the same place
mace-torch uses) after reading the licence:

```bash
cosmace download-omol --accept-license
```

or point `COSMACE_OMOL_MODEL` at an existing copy of `MACE-omol-0-extra-large-1024.model`. Check the installation with:

```bash
cosmace info
```

It lists the version, the trained elements and the MACE-OMol file it found.

A GPU is optional (`--device cuda`). If the PyTorch build that pip installs does not match your CUDA version, install
PyTorch first as described on [pytorch.org](https://pytorch.org), then this package.

To run the tests, clone the repository and run `pip install ".[test]"` and then `pytest` in its directory.

## Examples

Download the examples and run them in their folder, one line after the other (seconds each on a laptop CPU):

```bash
git clone --depth 1 https://github.com/yueyue2299/CosMACE.git cosmace-examples
cd cosmace-examples/examples
cosmace download-omol --accept-license   # once; skipped if the MACE-OMol file is already there
cosmace run water.inp                    # input card: water, relaxed with MACE-OMol first
cosmace run acetate.inp                  # input card: an anion (charge -1)
cosmace predict ethanol.xyz --optimize   # an .xyz file
python water_ethanol.py                  # Python: profiles, then ln γ from COSMO-SAC 2002
```

Each `cosmace` line writes `<name>.json`, `<name>.npz` and `<name>_relaxed.xyz` next to its input.
[`examples/README.md`](examples/README.md) explains the files and shows the expected output.

## Use

The simplest route is an input card, a short text file with the charge and the coordinates (Å). The `opt` line relaxes
the structure with MACE-OMol first; leave it out to use the coordinates as given.

```text
charge 0
opt
coords
O   0.0000  0.0000  0.0000
H   0.9584  0.0000  0.0000
H  -0.2400  0.9279  0.0000
end
```

```bash
cosmace run water.inp
```

This writes, next to the card and over any earlier results, `water.json` (profiles, area, volume, dielectric energy),
`water.npz` (per-segment arrays) and, with `opt`, `water_relaxed.xyz`. Add `--device cuda` for a GPU and `--turbo`
for a faster charge solve on large molecules (below).

`charge` is required. The items may come in any order, keywords and element symbols ignore case, and `#` starts a
comment. `opt` keeps your conformer: it does not search conformers. If it does not converge, the results are still
written and a `WARNING:` line gives the final fmax. A bad card stops with a message naming the line and writes nothing.

Command line with an `.xyz` file (writes `ethanol.json` with the profile, area, volume and dielectric energy, and
`ethanol.npz` with the per-segment arrays):

```bash
cosmace predict ethanol.xyz --optimize
```

In the JSON, `profiles_A2` holds the σ-profiles p(σ)·A (Å², on `sigma_grid`) for COSMO-SAC 2002 and, split into their
levels, for 2010 (`nhb`, `OH`, `OT`) and DHB (`nhb`, `HB`). `meta.time_s` gives the wall time spent on the
MACE-OMol relaxation (`null` without one) and on CosMACE (cavity, potential, screening charges and profiles);
loading the models is not counted.

Python:

```python
import cosmace

r = cosmace.predict(["O", "H", "H"], [[0, 0, 0], [0.9584, 0, 0], [-0.24, 0.9279, 0]], charge=0,
                    optimize=True)
r.sigma_grid, r.profile        # σ (e/Å²) and p(σ)·A (Å²), 101 points, averaged with a_eff = 5.962593 Å²
r.area_A2, r.volume_A3         # cavity area and volume
r.E_diel_kcal                  # Gauss-corrected dielectric energy (kcal/mol)
r.surface, r.V, r.q, r.sigma   # segments, potential (V, up to a constant), screening charges, σ
r.meta["time_s"]               # wall time (s): {"mace_omol_relax": ..., "cosmace": ...}
```

Good practice (details in the model card):
- relax the structure with MACE-OMol (`opt` in a card, `--optimize` on the command line); relaxation keeps your conformer, choosing conformers is up to you;
- closed-shell molecules and ions only; trained on H Li Be B C N O F Na Mg Al Si P S Cl K Ca As Se Br Sb I;
- the potential has an arbitrary offset; σ, the profile and the dielectric energy do not;
- large molecules (more than 12,000 cavity segments, roughly 150 atoms): `--turbo` / `turbo=True` stops the
  iterative charge solve at a relative residual of 1e-6 instead of 1e-10, in about half the iterations; on the
  molecules we tested (12,000–150,000 segments) the σ-profile moved by less than 1e-5 (relative L1). Smaller
  molecules are solved exactly and do not change.

Units: coordinates Å; V volt; charges e; σ e/Å²; areas Å²; volumes Å³; energies kcal/mol.
Conformer weighting with the 2002 parameters uses E_gas + √f_pol·E_diel with f_pol = 0.6932.

## Activity coefficients

`cosmace.predict` also returns the profiles of the three COSMO-SAC parameter sets fitted on protocol-v5 surfaces
(`r.profiles`: "2002" 101 values; "2010" 3 x 101 non-HB / OH / OT with the P_HB damping; "DHB" 2 x 101
non-HB / HB from VSEPR hydrogen-bond centres):

```python
from cosmace.sac import COSMOSAC, TSAC, load_params

m = COSMOSAC("2010")                    # or "2002", "DHB"
lng1, lng2 = m.lngamma(r1.profiles["2010"], r2.profiles["2010"], (r1.area_A2, r1.volume_A3),
                       (r2.area_A2, r2.volume_A3), T=298.15, x1=0.3)
TSAC().lngamma(r1.profile, r2.profile, (r1.area_A2, r1.volume_A3), (r2.area_A2, r2.volume_A3), 298.15, 0.3)
load_params("DHB")                      # values, equations, conventions, what the set was fitted to
```

The 2010 / DHB H-bond typing (`cosmace.sac.typing`) covers H, B, C, N, O, F, Na, Si, P, S, Cl, Ge, As, Se, Br, Sn,
Sb, Te, I; for other elements only the 2002 profile is returned. tSAC is the TeNNet-SAC segment-activity network
fine-tuned on protocol-v5 profiles (10-member ensemble). All sets were fitted on DFT (protocol v5) surfaces and are
used unchanged with CosMACE surfaces.

## Tests

```bash
pytest                 # about 1 min on a laptop CPU
pytest --runslow       # also reproduces the reference potentials and paper scores of all 139 VLE139 compounds (+ ~1 min)
```

The tests check, among others, that the cavities of the VLE139 compounds are rebuilt exactly; that the model
reproduces the reference potentials of the released model on all 171,200 cavity points (max deviation ≤ 2e-4 V; the
reference was computed by the paper's pipeline on a GPU when the model was scored); that it reproduces the paper's
per-molecule potential errors and dielectric energies on these compounds (VLE-set means 0.0046 V and 0.020 kcal/mol);
that the DFT potential → σ-profile → dielectric energy chain reproduces the reference implementation (≤ 1e-9); that the 2010 / DHB H-bond profiles match the reference
typing on all 139 compounds; and that the four COSMO-SAC variants reproduce reference activity coefficients
(≤ 1e-6). `tests/data/` holds the geometries, DFT cavities and potentials of the VLE139 compounds; the training data
are not distributed.

## Citation and licence

Please cite the CosMACE paper ([arXiv:2612.40956](https://arxiv.org/abs/2612.40956)):

```bibtex
@misc{yang2026cosmace,
      title={DFT-level continuum solvation from small molecules to proteins with an equivariant neural network},
      author={Yue Yang and Hsuan-Hao Hsu and Shiang-Tai Lin},
      year={2026},
      eprint={2612.40956},
      archivePrefix={arXiv},
      primaryClass={physics.chem-ph},
      url={https://arxiv.org/abs/2612.40956},
}
```

Please also cite MACE-OMol (Batatia et al., arXiv:2401.00096); for tSAC also TeNNet-SAC (Yang & Lin,
J. Chem. Inf. Model. 2025, doi:10.1021/acs.jcim.5c01804). Code and weights: MIT (see `LICENSE`); MACE-OMol: ASL, non-commercial
(`THIRD_PARTY_NOTICES.md`).
