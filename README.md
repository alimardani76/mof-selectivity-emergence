# MOF selectivity emergence

**Data and computational workflow for Henry-law CO₂/N₂ selectivity under prescribed interaction pathways in rigid metal–organic frameworks.**

238 rigid ARC–MOFs at 298 K; corrected WCA reference, neutral LJ and charged LJ endpoints, and a selected eight-framework charge-first control. The repository contains the study's numerical data, charged coordinates, representative model definitions and native records, executable analysis and the final scientific artwork.

## Start here

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python analysis/reproduce.py --root . --out generated/analysis
python analysis/endpoint_sensitivity.py
python figures/source/plot_interaction_figures.py
python figures/source/plot_v48.py
```

The first two scripts reproduce the published numerical results using archived evidence; they do not launch a new simulation campaign. The full output tables are also supplied, so the reported analyses can be inspected without fitting or simulating. Run normal Python (not `python -O`), because the verification uses assertions. See `simulation/README.md` for the representative corrected WCA replay and RASPA records; see `ml/README.md` for archived predictions, fold membership and optional refitting.

## V4-8 neutral-path analysis

The eight-framework, million-pose neutral-path replay is stored in `data/m12_m59/`, including gas- and seed-level cross-energies, the fixed-reference and reweighted selectivities, crossing decisions, precision gates, structural checks and provenance. The population endpoints, charged-path results and ML evidence remain unchanged. The older neutral grid in `data/derived/grid.csv` is retained as historical evidence.

Regenerate Figure 7, revised Figure S5 and the new SI tables without simulations:

```sh
python figures/source/plot_v48.py
```

Outputs are written to `generated/v4_8/`. For a fresh neutral-path replay, install the dependencies in `simulation/switching/v4_8/requirements.txt` and run the pinned workflow:

```sh
python simulation/switching/v4_8/run.py --repo . --workers 8 --out generated/v4_8/replay
```

This reuses the authenticated proposal streams, not independent samples. Raw insertion traces are generated locally and are not deposited here.

## Repository map

| Directory | Contents |
| --- | --- |
| `data/` | Authoritative corrected population table, native gas-level rows, seed-level switching/model sensitivity, uncertainty, endpoint-pair and spatial diagnostics |
| `structures/` | All 238 original charged CIFs and cohort provenance |
| `simulation/` | Corrected WCA implementation and all per-job numerical records, representative WCA/RASPA inputs and outputs, switching and sensitivity source, spatial fields |
| `analysis/` | Portable reaggregation, uncertainty, matching and transferability verification |
| `ml/` | Exact features/targets, random and grouped OOF predictions, fold assignments, model definition and optional refit |
| `figures/` | Final vector artwork for all seven main and eleven SI figures, graphical abstract, numerical source mapping and plot-generation scripts |

## Authoritative quantities

`data/corrected_wca_238.csv` defines the retained population. Use `lnS_wca_corrected`, `lnS_LJ_unchanged`, `lnS_full_unchanged`, `delta_lnS_attr_corrected` and `delta_lnS_elec_unchanged`. Any original/historical WCA or attraction columns are superseded. The companion historical descriptor table is supplied for its original geometry features, not its obsolete WCA targets. The alias mapping retains M081 and M189 for provenance; both are excluded from the 238-framework analysis. Native gas records retain the original 240 identifiers; filter against the retained table. The six independent M085 full-state runs are separate diagnostic data, not replacements of the original population endpoints.

## Scope of reproducibility

This release supports numerical reproduction from retained data and representative repulsive-model replay. It does not claim exact historical simulation replay across every framework, experimental validation, alternate framework-charge robustness, connected pore accessibility or fully converged rare-event tails. Native per-insertion arrays, restart files, previous manuscript versions and private correspondence are excluded. See the source mapping in `figures/README.md` for exact supplied vector artwork versus numerical regenerations.

## Citation and rights

Cite the accompanying research article when available and the ARC–MOF database: Burner et al., *Chemistry of Materials* (2023), https://doi.org/10.1021/acs.chemmater.2c02485; data https://doi.org/10.5281/zenodo.6908727. The dataset release associated with the archived `ARCMOF_20241004.tar.gz` is https://doi.org/10.5281/zenodo.13891643 (CC BY 4.0). Exact selected CIF hashes are retained; the parent archive was not independently authenticated in full. See `LICENSE.md` for rights distinctions.
