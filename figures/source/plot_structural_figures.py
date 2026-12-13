from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
O=Path(__file__).resolve().parents[2]/'generated/structural_figures'; O.mkdir(parents=True,exist_ok=True)
import shutil
for name in ['population_structural.csv','structure_groups.csv','spatial_fields.csv','spatial_comparisons.csv']:
 shutil.copyfile(Path(__file__).resolve().parents[2]/'data/structural'/name,O/name)
shutil.copyfile(Path(__file__).resolve().parents[2]/'ml/ml_metrics.csv',O/'ml_metrics.csv')
plt.rcParams.update({'font.family':'Arimo','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':11,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'savefig.dpi':250})
blue='#365A82'; teal='#168C91'; grey='#8F9DA8'; orange='#B76A29'; black='#213442'
from matplotlib.transforms import ScaledTranslation
# Frozen artwork: shift each panel letter 4 pt left and 5 pt upward.
def letter(ax,l):
    offset = ScaledTranslation(-4/72, 5/72, ax.figure.dpi_scale_trans)
    ax.text(-.13,1.065,l,transform=ax.transAxes + offset,fontsize=15,fontweight='bold',va='top')
def save(fig,n): fig.savefig(O/n,bbox_inches='tight',pad_inches=.12); plt.close(fig)
d=pd.read_csv(O/'population_structural.csv'); f,ax=plt.subplots(1,2,figsize=(7.1,3.55),gridspec_kw={'width_ratios':[1.1,1]}); f.subplots_adjust(left=.12,right=.98,bottom=.18,top=.88,wspace=.50)
for metal,color in [('Co',teal),('Ni',blue)]:
 s=d[d.metal==metal]; ax[0].scatter(s.charge_rms_e_cif,s.E,c=color,s=15,alpha=.72,label=f'{metal} (n={len(s)})',linewidths=0)
for a in ['M029','M085']:
 s=d[d.alias==a].iloc[0]; ax[0].scatter(s.charge_rms_e_cif,s.E,facecolors='none',edgecolors=black,s=65,linewidths=1.1); ax[0].annotate(a,(s.charge_rms_e_cif,s.E),xytext=(-5,-11 if a=='M085' else -14),textcoords='offset points',ha='right',fontsize=8)
ax[0].set(xlabel='RMS site charge (e)',ylabel='Electrostatic increment, E');ax[0].legend(loc='upper left',frameon=False);letter(ax[0],'A')
g=pd.read_csv(O/'structure_groups.csv');g=g[g.grouping=='all_topology_lists:Crystalnet'].copy();g['group']=g.group.fillna('Unassigned');g=g.sort_values(['n','group'],ascending=[True,False]); y=np.arange(len(g));ax[1].barh(y,100*g.top24_fraction,color=teal);ax[1].set_yticks(y,g.group);ax[1].set(xlabel='Upper-24 membership (%)',xlim=(0,123));ax[1].set_xticks([0,25,50,75,100]);
for j,(_,r) in enumerate(g.iterrows()):ax[1].text(100*r.top24_fraction+2,j,f'{int(r.top24_n)}/{int(r.n)}',va='center',fontsize=8)
letter(ax[1],'B');save(f,'SI_candidate_population.pdf')
s=pd.read_csv(O/'spatial_fields.csv');s=s[s.spacing==.75];c=pd.read_csv(O/'spatial_comparisons.csv');f,ax=plt.subplots(1,2,figsize=(7.1,3.3));f.subplots_adjust(left=.12,right=.98,bottom=.20,top=.87,wspace=.38)
labels=['M029 CO₂','M029 N₂','M085 CO₂','M085 N₂']; pairs=[('M029','CO2'),('M029','N2'),('M085','CO2'),('M085','N2')];x=np.arange(4);w=.34
for i,mode in enumerate(['lj_only','full']):
 vals=[100*s[(s.mof==a)&(s.gas==b)&(s['mode']==mode)].top1pct_mass.iloc[0] for a,b in pairs];ax[0].bar(x+(i-.5)*w,vals,width=w,color=[grey,teal][i],label=['LJ only','Full'][i])
ax[0].set_xticks(x,labels,rotation=35,ha='right');ax[0].set(ylabel='Weight in top 1% of grid (%)',ylim=(0,85));ax[0].legend(frameon=False);letter(ax[0],'A')
for i,(k,label,col) in enumerate([('grid_delta_log_mean','Grid integral',teal),('native_delta_log_KH','Historical Widom',blue)]):
 vals=[c[(c.alias==a)&(c.gas==b)][k].iloc[0] for a,b in pairs];ax[1].bar(x+(i-.5)*w,vals,width=w,color=col,label=label)
ax[1].set_xticks(x,labels,rotation=35,ha='right');ax[1].set(ylabel='Full − LJ log enhancement',ylim=(0,2.4));ax[1].legend(frameon=False);letter(ax[1],'B');save(f,'SI_candidate_spatial.pdf')
m=pd.read_csv(O/'ml_metrics.csv');f,ax=plt.subplots(1,2,figsize=(7.1,3.4));f.subplots_adjust(left=.13,right=.98,bottom=.22,top=.88,wspace=.4)
for j,(group,title) in enumerate([('all_topology_lists:Crystalnet','Topology (n = 228)'),('mc-clusters:cluster_id','Metal cluster (n = 237)')]):
 a=ax[j]; q=m[(m.grouping==group)&(m.target=='E')]; x=np.arange(3); panels=['geometry','charge','combined'];
 for i,(split,col) in enumerate([('random',grey),('grouped',teal)]):
  vals=[q[(q.split==split)&(q.panel==p)].mae.iloc[0] for p in panels];a.bar(x+(i-.5)*w,vals,width=w,label=split.capitalize(),color=col)
  base=q[q.split==split].baseline_mae.iloc[0];a.axhline(base,color=col,ls='--' if i else ':',lw=1.3)
 a.set_xticks(x,['Geometry','Charge','Combined'],rotation=20,ha='right');a.set(ylabel='OOF MAE in E',ylim=(0,.57));a.text(.5,1.045,title,ha='center',transform=a.transAxes,fontweight='bold');letter(a,'AB'[j])
ax[0].legend(frameon=False);save(f,'SI_candidate_grouped_ML.pdf')
# merge untouched vector pages
import fitz
book=fitz.open()
for p in ['SI_candidate_population.pdf','SI_candidate_spatial.pdf','SI_candidate_grouped_ML.pdf']:
 doc=fitz.open(O/p);book.insert_pdf(doc);doc.close()
book.set_toc([[1,'Population chemistry',1],[1,'Spatial insertion weight',2],[1,'Grouped validation',3]]);book.save(O/'Stage2_SI_Figure_Candidates.pdf',garbage=4,deflate=True);book.close()
