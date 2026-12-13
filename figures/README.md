# Figures and sources

`published/` contains the final publication artwork: seven main figures, eleven supplementary figures and the graphical abstract. Stable filenames identify the scientific source; the `manuscript_figure` column of `figure_sources.csv` gives the figure order. The graphical abstract PDF is authoritative; PNG, TIFF and SVG are exports of that same artwork.

## Reproduce the publication artwork

From the repository root, install the project requirements and the PDF-production dependency `pypdf`. The refinement script uses the Arimo regular and bold fonts (Linux croscore paths); adjust its font paths if needed.

```sh
python -m pip install -r requirements.txt pypdf
mkdir -p generated/figure-inputs
git archive 59888bf7499032d466d4127be074dc9114d6d771 figures/published | tar -xf - -C generated/figure-inputs
python figures/source/refine_figures.py --source generated/figure-inputs/figures/published --output generated/publication_figures --data data
```

The pinned Git tree supplies the exact input vector panels without duplicating them in the current tree. The script retains the plotted data geometry, refines typography, alignment and categorical visual encoding, and reconstructs the charge-model contrast and independent-sampling panels from the deposited numerical tables. It also exports the final graphical abstract. No simulations or model fitting are required. Regeneration writes to `generated/`, not to the deposited artwork.

## Numerical plot-generation sources

```sh
python figures/source/plot_interaction_figures.py
python figures/source/plot_remaining.py
python figures/source/plot_v48.py
python figures/source/plot_structural_figures.py
python figures/source/interaction_response/reproduce.py
```

The figure-source mapping identifies the numerical inputs and generation scripts for each figure. The structure composite and graphical abstract use `source/structure/build_composite.py` and `source/toc/draw_toc.py`. Some source panels were manually assembled; numerical plot regeneration alone is not a pixel-identical reconstruction of those panels. The publication refinement uses the deposited vector inputs instead.
