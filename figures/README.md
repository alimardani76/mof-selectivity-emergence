# Figures and sources

`published/` contains the exact publication artwork. Filenames are stable scientific source identifiers; the `manuscript_figure` column in `figure_sources.csv` gives the current figure order. The source mapping identifies the numerical data for each panel. Do not overwrite the deposited artwork when regenerating plots.

```sh
python figures/source/plot_interaction_figures.py
python figures/source/plot_remaining.py
python figures/source/plot_v48.py
python figures/source/plot_structural_figures.py
python figures/source/interaction_response/reproduce.py
```

The last command reconstructs the revised population panels, reverse-path/EQeq comparison and matched-framework sampling panel using the original vector panels and deposited numerical tables. `plot_v48.py` regenerates the neutral-path energetic and redistribution figure and its SI counterpart. Historical generation scripts retain their original numerical output filenames; the figure-source mapping identifies which artwork is current. The structure composite and graphical abstract use `source/structure/build_composite.py` and `source/toc/draw_toc.py`. Some earlier artwork includes manually assembled panels; numerical regeneration is not claimed to be pixel-identical for those panels.
