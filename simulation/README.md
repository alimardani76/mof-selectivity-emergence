# Simulation definitions and reproducibility

The calculations use rigid framework/guest geometries at 298 K and Henry-law Widom insertion. `WCA` is the corrected repulsive reference, `LJ-only` is uncharged shifted/truncated Lennard–Jones, and `full` includes the assigned framework and guest charges. LJ cutoff is 12 Å in the RASPA models, Lorentz–Berthelot mixing, no LJ tail correction. See the representative force-field JSONs and simulation decks for model-specific values, cell replication and Ewald settings. The N₂ charge-only site has no LJ interaction.

## Corrected repulsive reference

`wca/wca_model.py` is the preserved energy kernel with a portable local-file resolver. Original source and precision routines are in `wca/source/`; those archived orchestration scripts reference the original campaign layout and are not drop-in batch runners. `wca/decks/` contains the exact representative WCA host/guest decks for M029 and M085. `wca/results/` contains all 1,428 retained per-job result records (238 × 2 gases × 3 streams). No per-pose weights or restart arrays are distributed. The portable driver reproduces one selected stream with the original PCG64 entropy. Full-stream factors agree to floating-point precision; archived configuration-draw byte hashes differ in the current Linux/NumPy environment, so this is numerical rather than byte-identical pose replay.

```sh
python simulation/wca/run_reference.py --alias M085 --seed 58101 --attempts 1000000
```

Positions are uniform in the periodic cell; orientations use uniform quaternions. Pair WCA energies are shifted to zero at the LJ minimum; explicit periodic images are used. The corrected estimator averages gas-specific cumulative factors before forming the log ratio. Its uncertainty is the maximum of the paired between-stream, raw, 500-batch and 10,000-block estimates; pooled ESS and disjoint-half guards are recorded. The archived within-stream covariance information cannot be fully regenerated without the original weight traces. The old LAMMPS export used a final-batch statistic and an inadequately authenticated orientation measure: historical WCA values and attraction increments must not be substituted for the corrected columns.

## RASPA3 records

`raspa/original/` contains the original three-seed M029 and M085 LJ-only and full native outputs (12 runs). `raspa/independent/production/` contains six additional executed M085 full-state decks, force-field/guest definitions and native outputs. `raspa/templates/` holds representative original templates; these are not asserted to be byte-identical executed historical decks. Native text/JSON output files are losslessly gzip-compressed. For an independent replay, install a compatible RASPA3 build and execute the supplied six-run decks in a fresh directory; exact historical binaries and dependency closure are not distributed. `data/raspa_final_gas_rows.csv` contains the original gas-level summary; retain only aliases in the corrected 238-row cohort for population analysis.

## Interaction switching, alternative guests and spatial fields

`switching/source/` and `sensitivity/source/` preserve the energy-scoring and analysis implementations. They were originally run with a specific RASPA fixed-position adapter and full archive layout; exact reruns of those campaigns are not promised by this release. Their seed-level results, model definitions, overlap and precision data are in `data/interaction/`. The alternative framework-charge arm was blocked; the six alternative-guest cases are not a general force-field validation. `spatial/` contains 11 completed field arrays and metadata. The fixed-orientation M029 full-CO₂ field did not finish; its adaptive variant is included. Spatial insertion weights do not establish connected accessibility or a specific adsorption site.
