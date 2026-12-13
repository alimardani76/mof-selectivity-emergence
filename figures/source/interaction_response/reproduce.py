"""Regenerate the revised population, charge-sensitivity and matched-sampling artwork."""
from pathlib import Path
import argparse
import subprocess
import sys
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--out',type=Path,default=Path('generated/interaction_figures'));a=p.parse_args();root=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
src=root/'figures/source/interaction_response';b=src/'baseline_panels'
subprocess.run([sys.executable,str(src/'compose_population.py'),str(b/'population.pdf'),str(out/'fig1_interaction_pathway.pdf')],check=True)
subprocess.run([sys.executable,str(src/'plot_charge_sensitivity.py'),'--baseline',str(b/'reverse_path.pdf'),'--contrasts',str(root/'data/charge_sensitivity/contrast_outcomes.csv'),'--output',str(out/'fig6_family_and_shortlist.pdf')],check=True)
subprocess.run([sys.executable,str(src/'plot_matched_sampling.py'),'--baseline',str(b/'matched_framework.pdf'),'--native',str(root/'data/m085_sampling/M085_M029_contrast.csv'),'--output',str(out/'fig4_matched_contrast.pdf')],check=True)
