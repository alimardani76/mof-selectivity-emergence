# Simulation definitions and reproducibility

Rigid frameworks and guests, 298 K, Henry-law Widom insertion. The corrected WCA state is a repulsive reference; LJ-only uses shifted/truncated Lennard–Jones; full includes the assigned framework and guest charges. RASPA models use a 12 Å LJ cutoff, Lorentz–Berthelot mixing and no LJ tail correction. The N₂ charge-only site has no LJ interaction. Representative force-field definitions and decks are provided.

## Repulsive reference and neutral coupling

`wca/results/` retains all 1,428 corrected jobs. `python simulation/wca/run_reference.py --alias M085 --seed 58101 --attempts 1000000` reproduces a representative stream numerically; byte-identical random draws are not guaranteed across software environments. Uniform cell positions and quaternions, explicit periodic images and the corrected gas-first estimator are used. The neutral coupling replay and its seed-level diagnostics are in `switching/v4_8/` and `data/m12_m59/`.

## Native RASPA3 evidence

`raspa/original/` retains 12 original M029/M085 native outputs; `raspa/independent/production/` retains six earlier independent M085 full-state runs. `raspa/additional/` contains three further independent full-state runs with their exact executed decks and native outputs. Repeat a deck in a fresh directory with compatible RASPA3; exact historical binaries are not distributed. Original population endpoint estimates are unchanged. The historical settings inventory is in `data/reproducibility/`.

## Alternative charges, guests and molecular accessibility

`sensitivity/eqeq/` contains the periodic EQeq solver, full-precision alternative force fields and matched-pose scoring source. `data/charge_sensitivity/` includes the validated seed-level results for five selected frameworks. The earlier guest-model sensitivity is in `sensitivity/source/` and `data/interaction/`. `accessibility/` provides orientation-resolved steric graph code; `spatial/` provides the archived spatial field arrays. Production replay of the charged switching and orientation analyses requires original pose arrays and the native fixed-position runtime, which are not included. The numerical estimates and their limitations are reproduced from deposited statistics; the hard steric proxy does not establish actual connected molecular accessibility.
