# Model card — CosMACE

## What it predicts

The electrostatic potential **V** (volt) that a molecule's DFT electron density and nuclei produce at the points of
its COSMO cavity, for COSMO **protocol v5**: ORCA 6 C-PCM with ε = 10⁶, Gaussian charges on the SwIG surface
(5 points/Å²), ωB97M-V/def2-TZVP (RIJCOSX), cavity radius table v5. Everything downstream is computed exactly, as
with the DFT potential: screening charges from the C-PCM linear system with the outlying-charge (Gauss) correction,
σ = q/area, COSMO-SAC averaging and σ-profile, cavity area and volume, and the Gauss-corrected dielectric energy.

**V is defined up to a molecule-wide constant.** The network was trained with a free offset per molecule; screening
charges, σ, the σ-profile and the dielectric energy are exactly invariant to that constant. Do not use the absolute V.

This is the model of the CosMACE paper.

## Model

| item | value |
|---|---|
| name / file | CosMACE, `cosmace/data/cosmace.pt` (sha256 `6bf314bd…`) |
| inputs | elements, Cartesian coordinates (Å), integer total charge; closed-shell singlet |
| backbone | MACE-OMol (MACE-omol-0, extra-large, frozen; sha256 `9b64b4fd…`), not distributed here (ASL licence); it receives the total charge as given |
| trainable part | 642,042 parameters: equivariant projection of the 19,456 MACE-OMol features per atom, a 2-layer element-agnostic MACE adapter (cutoff 6 Å), latent atomic charges (Σq = Q), dipoles and quadrupoles, a probe coupling from the atoms within **r_c = 5 Å** to every cavity point, and a screened multipole potential of the latent multipoles over all atoms (long-range field, including the net charge) |
| semi-empirical input | none (no xTB or other charges at any stage) |
| symmetry | V is invariant when the molecule and its cavity points are rotated or translated together; Σq = Q exactly |
| training | from scratch, 300 epochs, random seed 5; weights = last epoch; one NVIDIA H200 GPU, 20 h |

## Training data

51,342 structures with protocol-v5 DFT potentials, split by molecular skeleton: 45,098 training, 2,256 validation,
3,988 held out for testing. Training structures by source:

| source | training structures |
|---|---|
| Tsai set: organic molecules at BP86/TZP minima (Tsai & Lin, AIChE J. 69, e17997, 2023) | 16,685 |
| OMol25 molecules up to 40 atoms (neutral) | 10,526 |
| OMol25 molecular clusters | 5,100 |
| ions (ionic-liquid ions and other ions) | 4,046 |
| OMol25 charged molecules | 3,174 |
| common compounds | 2,888 |
| water clusters and hydrated ions | 1,111 |
| small common molecules | 844 |
| high-charge structures (Q −13 … +29, 40–766 atoms; 235 cations, 83 anions) | 318 |
| zwitterions | 252 |
| rare motifs | 96 |
| ion pairs | 58 |

The 318 high-charge structures are MACE-OMol-relaxed intact cations and anions. 102 (40–236 atoms) carry
ωB97M-V/def2-TZVP potentials, 46 of them computed on a coarser cavity (1.5 points/Å²). The other 216 (all |Q| ≥ 3,
124–766 atoms, where the training level is too costly) carry BP86/def2-SVP or BP86/ma-def2-SVP potentials (65 of them
on the coarser cavity) and are weighted 1/10 of a ωB97M-V label.

Training and validation molecules are closed-shell singlets; entries found RKS-unstable were relaxed with MACE-OMol and
recomputed or removed. **Trained on 22 elements:** H, Li, Be, B, C, N, O, F, Na, Mg, Al, Si, P, S, Cl, K, Ca, As, Se,
Br, Sb, I. Other elements are refused unless `allow_untrained_elements=True` (untested). The cavity radius table
additionally covers Rb, Sr, Cs, Ba, Ga, Ge, In, Sn, Te, Tl, Pb, Bi, At and the noble gases, but no transition metals,
lanthanides, Po, Rn or period-7 elements.

The training geometries and surfaces are not distributed. The tests of this package use the 139 compounds of the VLE
set (VLE139, public molecules), whose geometries, DFT surfaces and potentials are included in `tests/data/`.

## Accuracy against DFT (protocol v5)

Test molecules share no molecular skeleton with any training structure (skeleton-grouped split). Metrics:
**rmse** = area-weighted RMS over the cavity of V(CosMACE) − V(DFT) after removing the area-weighted mean of the
difference (volt); **panel** = RMS of the 36 changes of ln γ∞ (COSMO-SAC 2002, 298.15 K) when the molecule is
solute or solvent with 18 reference solvents, CosMACE vs DFT profile; **E_diel** = Gauss-corrected dielectric energy.

| held-out set | molecules | rmse median [V] | panel median | E_diel mean abs. error [kcal/mol] |
|---|---|---|---|---|
| Tsai set | 1,563 | 0.0067 | 0.008 | 0.043 |
| off-equilibrium set (neutral OMol25 structures, all but 15 away from a minimum) | 667 | 0.0231 | 0.042 | 0.218 |
| ions | 91 | 0.0079 | 0.028 | 0.113 |
| clusters and other charged species (OMol25 charged molecules and clusters, hydrates, further ions, ion pairs, zwitterions, rare motifs) | 1,171 | 0.0231 | 0.067 | 0.439 |
| VLE set (139 compounds, training compounds) | 139 | 0.0041 | — | 0.020 |

By total charge and kind of structure (held-out rmse median): neutral molecules at a minimum 0.0068 V, neutral
off-minimum snapshots 0.022 V; ±1 at a minimum 0.008–0.013 V, snapshots 0.024–0.025 V; ±2 snapshots 0.024–0.030 V;
±3 snapshots 0.040–0.048 V.

**High charges.** On 69 held-out cations of +3 to +20 (40–636 atoms; reference ωB97M-V/def2-TZVP up to 120 atoms,
BP86/def2-SVP above), 1 has a σ-profile farther than L1 = 0.30 from the reference (the same architecture at 5 Å
trained without these data: 13); 0 of 10 held-out anions. On 60 further held-out high-charge structures (Q −20 … +29,
42–788 atoms), 2 are that far. Villin headpiece at +6 (580 atoms, BP86/def2-SVP reference): L1 0.045.

Activity coefficients (VLE set, 139 compounds, binary VLE data points, COSMO-SAC 2002): mean |ln γ(CosMACE
surface) − ln γ(DFT surface)| = **0.0025**. These compounds are among the training compounds (in-sample). The same
architecture trained on 7 % of the data with every VLE-set skeleton excluded gives 0.0153 / 0.0163 / 0.0113 (three
seeds) — the held-out estimate. For scale: rotating a molecule before its cavity is built changes ln γ by 0.0045 on
average (DFT surfaces show the same discretisation effect).

Conformer energies: on 60 conformers of cyclic peptides, the pair RMS of √f_pol·ΔE_diel against DFT is 0.20 kcal/mol.
Long-range polarity: the potential ramp along Ac-(Gly)₁₂-NHMe is reproduced to 0.98 of its DFT magnitude.
Failures: 5 of the 3,631 scored structures (the held-out sets above plus the VLE set) have an offset-free potential
error above 2 V somewhere on the cavity (worst 2.7 V).

## Limitations and required practice

- **Closed-shell only.** Odd electron counts are refused; open-shell singlets (diradicals) cannot be detected from
  the input and are outside the training data.
- **Use MACE-OMol-relaxed geometries** (`--optimize` / `optimize=True`). The training structures are near-minimum
  geometries; clashed or far-from-minimum structures (e.g. raw snapshots with overlapping molecules) can give errors
  of volts, which relaxing removes in the cases examined. Relaxation keeps the given conformer; choosing conformers is
  the user's task.
- **Charge.** Give the true total charge. The error grows with the charge (held-out rmse median 0.0068 V for neutral
  molecules at a minimum, 0.040–0.048 V for ±3 snapshots); from |Q| = 3 on, most training labels are BP86 rather than
  protocol-v5 DFT. For charged structures of thousands of atoms no DFT reference exists to check the potential.
- **Orientation averaging.** The cavity discretisation is tied to the laboratory frame, so σ-profiles change slightly
  with the molecule's orientation (for DFT and CosMACE alike). Average ≥ 4 orientations in production
  (`n_orientations`) and **≥ 9 for regular chains (oligomers, polymers)**, where every repeat unit has the same
  orientation and the errors add up coherently.
- **V is defined up to a constant** (see above).
- **Fixed cavity radii.** Trained on the v5 radius table only; other radii raise the potential error 2.5–4.5×.
- Not for periodic systems, excited states, or solvents other than the conductor limit used by COSMO-SAC.

## Cost

104-atom cyclic peptide, from the optimized geometry to the screening charges: 9.7 s on a 36-core CPU node and
0.40 s on one NVIDIA H200 GPU; the DFT COSMO single point takes 836 s on the same CPU node (86× and 2,100× slower).
Cavity construction and the charge solve dominate above a few thousand atoms (6,500-atom antibody Fab fragments: about
3,200 s on one H200, cavity time extrapolated from smaller structures).
`turbo` stops the iterative charge solve (used above 12,000 cavity points) at a relative residual of 1e-6 instead of
1e-10, which takes about 0.55× the iterations. On a laptop CPU (Apple silicon, 4 threads) this package computes the
potentials of all 139 VLE-set compounds in about 12 s.

## Licence and use

Code and weights: MIT. CosMACE needs MACE-OMol, which is licensed for non-commercial use only (ASL); see
`THIRD_PARTY_NOTICES.md`. Citation: the CosMACE paper (Yang, Hsu and Lin, arXiv:2612.40956; `CITATION.cff`), MACE-OMol and OMol25.
