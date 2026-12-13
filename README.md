# MOF selectivity emergence

Data and computational methods for Henry-law CO₂/N₂ selectivity along prescribed interaction pathways in 238 rigid ARC–MOFs at 298 K. The repository provides corrected repulsive-reference calculations, neutral and charged Lennard–Jones endpoints, selected interaction-switching controls, energetic and configurational response analysis, framework-charge sensitivity, prediction results and publication figures.

## Reproduce the reported numerical results

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python analysis/reproduce.py --root . --out generated/analysis
python analysis/endpoint_sensitivity.py
python analysis/reproduce_interaction_response.py
python analysis/spherical_probe.py . --out generated/spherical_probe
```

These scripts reaggregate the archived evidence without new simulations or model fitting. The original 238-framework endpoint table remains authoritative. See [simulation methods](simulation/README.md), [machine-learning data](ml/README.md) and [figure reproduction](figures/README.md).

## Data and computational sources

| Location | Contents |
| --- | --- |
| `data/corrected_wca_238.csv`, `data/derived/` | Corrected population, matching, switching and ranking results |
| `data/m12_m59/` | Eight-framework neutral-path energetic response, redistribution and crossing statistics |
| `data/charge_sensitivity/` | Five-framework REPEAT–EQeq comparison; seed-level effects, 15 paired contrasts, precision and periodic validation |
| `data/m085_sampling/` | Independent native M085 cohorts, gas-specific statistics, enhancement ratios and convergence diagnostics |
| `data/molecular_accessibility/` | CO₂ orientation-resolved graph classification, threshold and resolution sensitivity, spherical-probe reference |
| `data/structural/chemistry/` | Periodic functional-group and SBU assignments, axial-contact counts and conditional comparisons |
| `data/reproducibility/` | Historical settings, hashes and software provenance |
| `structures/`, `simulation/` | CIFs, force fields, archived simulation records, executable numerical kernels and production sources |
| `ml/` | Exact descriptors, out-of-fold predictions, grouped validation and residual compensation |
| `figures/` | Publication artwork, source-data mapping and generation scripts |

## Computational reproduction

The neutral-path replay can be run with `python simulation/switching/v4_8/run.py --repo . --workers 8 --out generated/neutral_path`. It reuses authenticated configuration streams rather than independent sampling. The [periodic EQeq implementation](simulation/sensitivity/eqeq/README.md) supports charge assignment from the pinned upstream parameters and CIFs. Three additional [native M085 runs](simulation/raspa/additional/README.md) include their exact input decks and losslessly compressed outputs. The archived [orientation-aware steric graph](simulation/accessibility/README.md) and charge-scoring routines require the original raw matched-pose arrays and compatible RASPALIB adapter, which are not deposited here. Seed-level numerical statistics permit independent reaggregation without those arrays.

## Authoritative quantities and scope

Use `lnS_wca_corrected`, `lnS_LJ_unchanged`, `lnS_full_unchanged`, `delta_lnS_attr_corrected` and `delta_lnS_elec_unchanged` in the corrected population table. M081 and M189 are excluded; historical gas-level summaries retain 240 identifiers and must be filtered against the retained 238. Native M085 cohorts are diagnostic and do not replace population endpoints. Charge-model sensitivity is evaluated for five selected frameworks; the molecular accessibility test is a hard-steric sensitivity analysis, not a transport measurement. Full-state rare-tail precision remains unresolved for selected frameworks. No general experimental adsorption validation is claimed. Historical settings are documented where authenticated, not assumed where missing.

## Citation and rights

Cite the accompanying article when available and Burner et al., *Chemistry of Materials* (2023), https://doi.org/10.1021/acs.chemmater.2c02485. ARC–MOF data: https://doi.org/10.5281/zenodo.6908727; parent dataset release https://doi.org/10.5281/zenodo.13891643 (CC BY 4.0). Cite Wilmer et al. for EQeq, https://doi.org/10.1021/jz3008485. See `LICENSE.md` for rights and attribution distinctions.
