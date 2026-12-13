# Figures and sources

`published/` contains the exact final figure PDFs and graphical abstract from the current manuscript. The final publication artwork is preserved even where historical manual panel assembly prevents a pixel-identical procedural remake. `source/` contains the available generation code and representative structural rendering inputs. `figure_sources.csv` maps every figure to the quantitative data used. Generated plots are written to `generated/` (except where an archived renderer explicitly specifies its own output); never overwrite the frozen publication artwork.

- `python figures/source/plot_interaction_figures.py` regenerates Figs. 2, 5, 6.
- `python figures/source/figure4/update_figure4.py` regenerates the cohort panel and composite from the original vector artwork.
- `python figures/source/structure/build_composite.py` rebuilds Fig. S8 from archived CIF-derived render panels. Full molecular rerendering uses the provided VTK/Gemmi renderer and its optional dependencies.
- `python figures/source/plot_structural_figures.py` regenerates the quantitative plots for S9–S11.
- `python figures/source/toc/draw_toc.py` regenerates the TOC from M085 coordinates and molecular definitions.
- `python figures/source/plot_remaining.py` provides numerical regenerations for the other figures.

## V4-8

Run `python figures/source/plot_v48.py` from the repository root to regenerate Figure 7, revised Figure S5 and the SI numerical tables from `data/m12_m59/`. Outputs are written to `generated/v4_8/`. The archived PDFs in `published/` contain the manuscript artwork. The original population and charged-state data are unchanged.
