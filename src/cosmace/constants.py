"""Units and fixed constants of the COSMO protocol v5 chain."""

BOHR = 0.529177249              # Å per bohr (value used by the ORCA .cpcm files of the training data)
HART2V = 27.211386245           # volt per hartree (potential: V / HART2V = φ in atomic units)
HARTREE_KCAL = 627.5095         # kcal/mol per hartree
KE_VOLT_ANGSTROM = 14.399645    # e / (4π ε0) in V·Å

# COSMO-SAC charge averaging. a_eff of the "2002" parameter set; r_av = sqrt(a_eff / π) ≈ 1.378 Å.
AEFF_2002_V5 = 5.962593         # Å²
AAVG = 3.571064                 # exponent factor of the averaging weights (f_decay)

# σ-profile grid: 101 bins, ±0.05 e/Å², width 0.001
SIGMA_RANGE = 0.05
SIGMA_INTERVAL = 0.001

F_POL_2002_V5 = 0.6932          # polarisation factor of the 2002 set (dielectric energy for conformer weights)
