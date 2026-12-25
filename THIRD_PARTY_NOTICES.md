# Third-party components and licences

## Required at run time, not distributed with this package

**MACE-OMol (MACE-omol-0, extra-large, `MACE-omol-0-extra-large-1024.model`)** — the frozen feature extractor of
CosMACE and the geometry relaxation. Distributed by its authors under the **Academic Software License (ASL)**,
https://github.com/gabor1/ASL, which is based on the GNU Public License but **does not permit commercial use**.
CosMACE cannot run without it, so any use of the CosMACE weights is bound by the ASL as well. The file is
downloaded from the authors' release (https://github.com/ACEsuit/mace-foundations, release `mace_omol_0`) only when
you run `cosmace download-omol --accept-license`; this package checks its sha256
(`9b64b4fd5153ca578c694abc57806d8111050de6ff652e695c9b525bc4d36469`). Cite: Batatia et al., "A foundation model for
atomistic materials chemistry", arXiv:2401.00096.

## Training data, not distributed with this package

**OMol25** (Levine et al., "The Open Molecules 2025 (OMol25) dataset", arXiv:2505.08762), CC BY 4.0: MACE-OMol was
trained on it, and part of the structures CosMACE was trained on come from it (see `MODEL_CARD.md`).

## Python dependencies (installed by pip)

| package | licence | use |
|---|---|---|
| mace-torch 0.3.16 | MIT | MACE-OMol model classes; interaction / product blocks of the CosMACE adapter |
| e3nn 0.4.4 | MIT | equivariant linear maps and spherical harmonics |
| PyTorch | BSD-3-Clause | network evaluation, conjugate-gradient solver |
| NumPy, SciPy | BSD-3-Clause | surface (Lebedev grids from `scipy.integrate.lebedev_rule`), linear algebra |
| ASE | LGPL-2.1-or-later | geometry relaxation (optional step) |

## Included material

**TeNNet-SAC** (Y. Yang, S.-T. Lin, J. Chem. Inf. Model. 2025, doi:10.1021/acs.jcim.5c01804;
https://github.com/yueyue2299/TeNNet-SAC), MIT licence, Copyright (c) 2025 Yue Yang: the Γ-predictor network
architecture (`cosmace/sac/tsac.py`) and its pretrained base weights (the trunk in `cosmace/data/tsac-orca-1.0.pt`).
The ten output heads in that file were fine-tuned for this release and are covered by this package's MIT licence.

The COSMO cavity construction (`cosmace/surface.py`) reproduces the Gaussian-charge (SwIG) surface of ORCA 6's C-PCM
implementation (scheme of Garcia-Ratés & Neese, J. Comput. Chem. 2020; grid constants matched to ORCA 6 output
files); no ORCA code is included.
