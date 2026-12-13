"""Numerical regeneration of publication plots from the fixed analysis tables.
Final author-formatted vector artwork is in figures/published; layout can differ.
"""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
R=Path(__file__).resolve().parents[2];D=R/'data';O=R/'generated/figures';O.mkdir(parents=True,exist_ok=True)
P=pd.read_csv(D/'derived/population.csv').set_index('alias');colors=['#64748b','#bb782c','#087b80'];plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120});rng=np.random.default_rng(18)
def save(f,n):f.tight_layout();f.savefig(O/n,bbox_inches='tight');plt.close(f)
def label(ax,s):ax.set_title(s,loc='left',fontweight='bold')
def panel(fig,axs):
 for a,k in zip(np.ravel(axs),'ABCD'):a.text(-.15,1.03,k,transform=a.transAxes,fontweight='bold',fontsize=12)
# Figure 1: state distributions, all individual paths, increment distributions and separate medians.
f,ax=plt.subplots(2,2,figsize=(7,6));a,b,c,d=ax.flat
for i,k in enumerate('WJF'):
 v=P[k].values;a.scatter(i+rng.uniform(-.11,.11,len(v)),v,s=7,color=colors[i],alpha=.45);a.plot([i,i],np.quantile(v,[.05,.95]),color='k',lw=1.2);a.hlines(np.median(v),i-.17,i+.17,color='k',lw=2)
a.axhline(0,color='gray',ls='--');a.set(xticks=range(3),xticklabels=['WCA','LJ-only','Full'],ylabel='ln S')
b.plot(range(3),P[list('WJF')].to_numpy().T,color='#8899aa',alpha=.13,lw=.6);b.plot(range(3),P[list('WJF')].median(),color='k',lw=2.2);b.axhline(0,color='gray',ls='--');b.set(xticks=range(3),xticklabels=['WCA','LJ-only','Full'],ylabel='ln S')
c.boxplot([P.A,P.E],tick_labels=['A','E']);c.set_ylabel('Increment in ln S');d.axis('off');w,a0,e=P[['W','A','E']].median();d.text(.03,.92,'Separate population medians',weight='bold',transform=d.transAxes);d.text(.03,.77,f'WCA: {w:.3f}  ({np.exp(w):.3f}×)\nLJ–WCA: {a0:.3f}  ({np.exp(a0):.2f}×)\nFull–LJ: {e:.3f}  ({np.exp(e):.2f}×)\n\n238/238 WCA N₂-favoring\n238/238 LJ CO₂-favoring',va='top',transform=d.transAxes,linespacing=1.5);panel(f,ax);save(f,'fig1_interaction_pathway.pdf')
# Figure 3: archived matched-fold metrics.
m=pd.read_csv(D/'v6_reported_phase3_metrics.csv');targets=['lnS_wca','delta_lnS_attr','delta_lnS_elec','lnS_full'];panels=['geometry','charge','combined'];f,ax=plt.subplots(1,2,figsize=(7,3.7));y=np.arange(4);width=.23
for j,p in enumerate(panels):
 q=m[m.features==p].set_index('target').loc[targets];ax[0].barh(y+(j-1)*width,q.R2,height=width,color=colors[j],label=p);ax[1].barh(y+(j-1)*width,q.MAE_over_training_median_MAE,height=width,color=colors[j])
for a in ax:a.set(yticks=y,yticklabels=['WCA','A','E','Full']);a.invert_yaxis();a.axhspan(1.5,2.5,color='#dceef0',zorder=-2)
ax[0].set_xlabel('Out-of-fold R²');ax[1].set_xlabel('MAE / training-median MAE');ax[1].axvline(1,color='gray',ls='--');ax[0].legend(frameon=False);panel(f,ax);save(f,'fig3_geometry_information.pdf')
# Gas-specific charging: original retained RASPA gas rows.
g=pd.read_csv(D/'raspa_final_gas_rows.csv').merge(P.reset_index()[['mof_id','alias']],on='mof_id',validate='many_to_one');lg=g.assign(logK=np.log(g.kh_mol_kg_Pa)).groupby(['alias','gas','mode']).logK.mean().unstack();delta=(lg.full-lg.lj_only).unstack();assert len(delta)==238
f,ax=plt.subplots(1,2,figsize=(7,3.3));se=P.W_SE;ax[0].scatter(np.arange(len(se)),se,s=9,color=colors[2]);ax[0].set(xlabel='Framework index',ylabel='Registered SE');ax[1].scatter(se,P.W,s=9,color=colors[0]);x=np.linspace(0,se.max()*1.08,50);ax[1].plot(x,-t.ppf(.975,2)*x,'--',color='gray');ax[1].set(xlabel='Registered SE',ylabel='WCA ln S');panel(f,ax);save(f,'figS1_precision_diagnostics.pdf')
f,ax=plt.subplots(1,2,figsize=(7,3.3));ax[0].scatter(delta.CO2,delta.N2,s=10,color=colors[2]);ax[0].set(xlabel='CO₂ charging log increment',ylabel='N₂ charging log increment');bins=np.linspace(delta.min().min(),delta.max().max(),31)
for k,c0 in zip(['CO2','N2'],colors[1:]):ax[1].hist(delta[k],bins=bins,alpha=.6,label=k,color=c0)
ax[1].set(xlabel='Full − LJ ln K',ylabel='Frameworks');ax[1].legend(frameon=False);panel(f,ax);save(f,'figS2_gas_specific_increment.pdf')
# Composition comparison and top-24 union.
meta=pd.read_csv(D/'structural/population_structural.csv').set_index('alias');f,ax=plt.subplots(1,3,figsize=(7,3.2));
for a,k in zip(ax,'WAE'):
 vals=[P.loc[meta.index[meta.metal==m],k].values for m in ['Co','Ni']];a.boxplot(vals,tick_labels=['Co','Ni'],showfliers=False)
 for j,v in enumerate(vals):a.scatter(j+1+rng.uniform(-.12,.12,len(v)),v,s=6,alpha=.35,color=colors[j])
 a.set_ylabel(k)
panel(f,ax);save(f,'figS3_family_details.pdf')
q=P[[k+'_rank' for k in 'WJF']]<=24;q=q[q.any(axis=1)].sort_values(['W_rank','J_rank','F_rank'],ascending=False);f,a=plt.subplots(figsize=(3.6,8.6));a.imshow(q.to_numpy(),cmap=ListedColormap(['#e9edf0','#087b80']),aspect='auto',interpolation='nearest');a.set(yticks=np.arange(len(q)),yticklabels=q.index,xticks=range(3),xticklabels=['WCA','LJ','Full']);a.tick_params(axis='y',labelsize=6);save(f,'figS4_shortlist_membership.pdf')
# Neutral coupling and original-endpoint nonadditivity. Both interval conventions retained.
grid=pd.read_csv(D/'derived/grid.csv');sw=pd.read_csv(D/'derived/switching.csv').set_index('alias');f,ax=plt.subplots(1,3,figsize=(10,3.8),gridspec_kw={'width_ratios':[1.2,1.2,1]});
for alias,z in grid.groupby('alias'):
 line=ax[0].errorbar(z.lambda_value,z.L,yerr=[z.L-z.point_lo,z.point_hi-z.L],marker='o',ms=2,lw=.8,label=alias);col=line[0].get_color();s=z[z.lambda_value<=.2];ax[1].errorbar(s.lambda_value,s.L,yerr=[s.L-s.family_lo,s.family_hi-s.L],color=col,marker='o',ms=2,lw=.8)
for a in ax[:2]:a.axhline(0,color='gray',ls='--');a.set(xlabel='LJ complement coupling λ',ylabel='ln S')
ax[0].legend(fontsize=6,frameon=False,ncol=2);ax[1].set_xlim(-.01,.21);y=np.arange(len(sw));ax[2].errorbar(sw.I_reference,y,xerr=[sw.I_reference-sw.I_reference_family8_lo,sw.I_reference_family8_hi-sw.I_reference],fmt='none',ecolor='#9eb9bf',lw=3);ax[2].errorbar(sw.I_reference,y,xerr=[sw.I_reference-sw.I_reference_point_lo,sw.I_reference_point_hi-sw.I_reference],fmt='o',color=colors[2],ms=3);ax[2].axvline(0,color='gray',ls='--');ax[2].set(yticks=y,yticklabels=sw.index,xlabel='Nonadditivity I');panel(f,ax);save(f,'figS5_interaction_switching.pdf')
# Pair structure metadata and absolute Henry coefficients.
ids=['M029','M085'];ch=pd.read_csv(R/'ml/03_CHARGE_FEATURES.csv').set_index('alias').loc[ids];F=pd.read_csv(R/'ml/features_targets.csv').set_index('alias').loc[ids];co=g[g.gas=='CO2'].assign(logK=lambda x:np.log(x.kh_mol_kg_Pa)).groupby(['alias','mode']).logK.mean().unstack().loc[ids].apply(np.exp);f,ax=plt.subplots(2,2,figsize=(7,5.5));x=np.arange(2);ax[0,0].bar(ids,ch.atom_sites,color=colors[:2]);ax[0,0].set_ylabel('Atom sites');
for a,values,cols0,labs,ylabel in [(ax[0,1],ch,['charge_min_e','charge_max_e'],['Minimum','Maximum'],'Assigned charge (e)'),(ax[1,0],F,['geom_df','geom_di'],['Df','Di'],'Pore diameter (Å)'),(ax[1,1],co,['lj_only','full'],['LJ only','Full'],'CO₂ Henry coefficient (mol kg⁻¹ Pa⁻¹)')]:
 for j,(k,l) in enumerate(zip(cols0,labs)):a.bar(x+(j-.5)*.35,values[k],width=.35,label=l,color=colors[j]);
 a.set(xticks=x,xticklabels=ids,ylabel=ylabel);a.legend(frameon=False)
panel(f,ax);save(f,'figS6_structure_metadata.pdf')
# M085 independent native estimates and native five-block halfwidths.
n=pd.read_csv(D/'derived/native_runs.csv');n=n[(n.alias=='M085')&(n['mode']=='full')&(n.gas=='CO2')&(n.seed>100000)].sort_values('seed');c0=pd.read_csv(D/'derived/m085.csv').set_index('cohort');f,a=plt.subplots(figsize=(6,3.3));a.errorbar(np.arange(1,len(n)+1),n.K,yerr=n.h,fmt='o',color=colors[2],capsize=3);a.axhline(c0.loc['original3','CO2_K'],color=colors[0],ls='--',label='Original three geometric mean');a.axhline(c0.loc['additional6','CO2_K'],color=colors[1],ls='-',label='Additional six geometric mean');a.set(xlabel='Additional seed index',ylabel='CO₂ Henry coefficient (mol kg⁻¹ Pa⁻¹)',xticks=np.arange(1,7));a.legend(frameon=False,fontsize=8);save(f,'figS7_M085_seed_diagnostics.pdf')
print('Saved eight numerical-regeneration figures to',O)
