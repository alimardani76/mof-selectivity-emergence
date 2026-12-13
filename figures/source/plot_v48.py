"""Regenerate revised Figure 7, SI Figure S5 and SI numerical tables from returned tables."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/m12_m59'
OUT=ROOT/'generated/v4_8/figures'; TEX=ROOT/'generated/v4_8/tables'
OUT.mkdir(parents=True,exist_ok=True);TEX.mkdir(parents=True,exist_ok=True)
f=pd.read_csv(DATA/'deliverables/M12_M59_selectivity.csv');g=pd.read_csv(DATA/'deliverables/M12_cross_energies.csv');s=pd.read_csv(DATA/'deliverables/M12_M59_seed_selectivity.csv');gs=pd.read_csv(DATA/'deliverables/M12_gas_seed.csv');b=pd.read_csv(DATA/'deliverables/M59_crossing_brackets.csv');d=pd.read_csv(DATA/'existing_checks/framework_diagnostics.csv')
order=sorted(f.alias.unique()); assert len(order)==8 and len(f)==72 and len(g)==144 and len(s)==216 and len(gs)==432
assert not f.precision_flag.any() and ((f.L>0)==(f.tangent>0)).all()
assert np.max(abs(s.identity))<1e-12 and max(gs.identity_residual.abs().max(),gs.reverse_residual.abs().max())<1e-10
assert (gs.KL_forward>=-1e-10).all() and (gs.KL_reverse>=-1e-10).all()
for n,c in [(200000,336),(1000000,96)]:
    z=pd.read_csv(DATA/f'replay_gate_{n}.csv');assert len(z)==c and z.passed.all() and (z.abs_error<=z.tolerance).all()
z=f[f.lambda_value==1].set_index('alias').loc[order].copy();z['share']=z.redistribution/(z.direct+z.redistribution);z['amplification']=np.exp(z.redistribution)
assert (z.redistribution_lo>0).all()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})
blue='#286B88'; orange='#D08A42'; dark='#263843'; gray='#7B8991'; palette=['#0072B2','#D55E00','#009E73','#CC79A7','#8E6914','#4C72B0','#8F5A3C','#5A6480']
# Main Figure 7: sampled signs and endpoint decomposition, distinct visual questions.
fig,axs=plt.subplots(1,2,figsize=(7.1,3.55),gridspec_kw={'width_ratios':[1,1.22]},layout='constrained')
a,c=axs
for l,m,col in [(.1,'o',blue),(.2,'s',orange)]:
    q=f[f.lambda_value==l]; a.errorbar(q.tangent,q.L,xerr=np.vstack([q.tangent-q.tangent_lo,q.tangent_hi-q.tangent]),yerr=np.vstack([q.L-q.L_lo,q.L_hi-q.L]),fmt=m,ms=4.8,capsize=1.6,elinewidth=.75,color=col,label=fr'$\lambda={l:.2f}$',zorder=3)
lo,hi=-.32,.30;a.axhline(0,color=gray,lw=.8);a.axvline(0,color=gray,lw=.8);a.plot([lo,hi],[lo,hi],ls='--',color=gray,lw=.9,zorder=1);a.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Fixed-WCA log selectivity',ylabel='Reweighted log selectivity');a.set_aspect('equal',adjustable='box');a.legend(frameon=False,loc='lower right',fontsize=8);a.set_title('A  Preference near reversal',loc='left',fontweight='bold',pad=25)
y=np.arange(len(z));c.barh(y,z.direct,height=.60,color=blue,label='Direct');c.barh(y,z.redistribution,left=z.direct,height=.60,color=orange,label='Redistribution');c.set_yticks(y,order);c.invert_yaxis();c.set_xlim(0,4.95);c.set_xlabel('Attraction-induced log-selectivity increment');c.set_title('B  Endpoint decomposition',loc='left',fontweight='bold',pad=25);c.xaxis.grid(True,alpha=.16);c.set_axisbelow(True)
for i,r in enumerate(z.itertuples()): c.text(r.direct+r.redistribution+.065,i,f'{100*r.share:.1f}%',va='center',fontsize=8,color=dark)
c.legend(frameon=False,loc='lower left',bbox_to_anchor=(0,1.0),ncol=2,fontsize=8,handlelength=1.2,columnspacing=.8,borderaxespad=.15)
fig.savefig(OUT/'fig7_energetic_redistribution.pdf');fig.savefig(OUT/'fig7_energetic_redistribution.png',dpi=300);plt.close(fig)
# SI S5 replacement: update neutral panels, exactly preserve the original I estimates and intervals.
fig=plt.figure(figsize=(7.1,6.1),layout='constrained');gr=fig.add_gridspec(2,2,height_ratios=[1,1.03]);a=fig.add_subplot(gr[0,0]);c=fig.add_subplot(gr[0,1]);ax=fig.add_subplot(gr[1,:]);
for m,col in zip(order,palette):
    q=f[f.alias==m];a.errorbar(q.lambda_value,q.L,yerr=q.L_hi-q.L,marker='o',ms=2.7,lw=1.0,elinewidth=.7,color=col,label=m);q=q[q.lambda_value<=.2];c.plot(q.lambda_value,q.L,marker='o',ms=2.8,lw=.9,color=col);v=q[q.lambda_value.isin([.1,.2])];c.errorbar(v.lambda_value,v.L,yerr=[v.L-v.L_family_lo,v.L_family_hi-v.L],fmt='none',elinewidth=.8,capsize=1.5,color=col)
for k in (a,c):k.axhline(0,color=gray,ls='--',lw=.8);k.set_xlabel(r'Attraction coupling $\lambda$');k.set_ylabel('Log selectivity, $L$')
a.set_title('A  Neutral path (pointwise intervals)',loc='left',fontweight='bold');c.set_title('Low-coupling detail',loc='left',fontweight='bold');c.set_xticks([0,.05,.1,.2]);c.set_xlim(-.012,.212)
a.legend(ncol=2,fontsize=7,frameon=False,loc='upper left',columnspacing=.6,handlelength=1.3)
# I_reference family-8 bounds in the returned existing_checks file are symmetric about estimate.
# Recover original marginal bounds using the original t_2 ratio, as in the retained V4-7 comparison.
d=d.set_index('alias').loc[order];v=d.I_reference.to_numpy();r=v-d.I_reference_family8_lo.to_numpy();r0=r*t.ppf(.975,2)/t.ppf(1-.05/16,2)
for i,(m,col) in enumerate(zip(order,palette)):
    ax.errorbar(v[i],i,xerr=r[i],fmt='none',ecolor=col,alpha=.32,elinewidth=4,capsize=3)
    ax.errorbar(v[i],i,xerr=r0[i],fmt='o',color=col,elinewidth=1.35,capsize=2,ms=4)
ax.axvline(0,color=gray,ls='--',lw=.8);ax.set_yticks(np.arange(len(order)),[m+('†' if m=='M085' else '‡' if m=='M084' else '') for m in order]);ax.invert_yaxis();ax.set_xlabel(r'Nonadditivity, $I=L_{11}-L_{10}-L_{01}+L_{00}$');ax.set_title('B  Four-state nonadditivity',loc='left',fontweight='bold');ax.legend([Line2D([0],[0],color=dark,lw=1.5),Line2D([0],[0],color=gray,lw=4,alpha=.45)],['95% pointwise','95% simultaneous (8 cases)'],frameon=False,loc='lower right',fontsize=8)
fig.savefig(OUT/'figS5_interaction_switching.pdf');fig.savefig(OUT/'figS5_interaction_switching.png',dpi=300);plt.close(fig)
# Save table bodies, preserve table S9's label at patch time. Other tables go at end of SI.
order_s9=['M002','M029','M043','M085','M089','M192','M084','M171']
rows=[]
for l,q in f.groupby('lambda_value'):
    q=q.set_index('alias').loc[order_s9];rows.append(f'{l:.2f} & '+' & '.join(f'{v:+.3f}' for v in q.L)+r' \\')
(TEX/'si_table_S9_body.tex').write_text(r'\begin{tabular}{r'+'r'*8+'}\n'+r'\toprule'+'\n'+r'$\lambda$ & '+' & '.join(order_s9)+r' \\'+ '\n'+r'\midrule'+'\n'+'\n'.join(rows)+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n',encoding='utf8')
rows=[]
for a in order:
    for gas in ['CO2','N2']:
        q=g[(g.alias==a)&(g.gas==gas)&(g.lambda_value==1)].iloc[0]
        fmt=lambda k:f'{q[k]:+.3f}'
        rows.append(a+' & '+('CO$_2$' if gas=='CO2' else 'N$_2$')+' & '+' & '.join(fmt(k) for k in ['mean_WCA_under_WCA','mean_LJ_under_WCA','mean_WCA_under_lambda','mean_LJ_under_lambda','KL_forward','KL_reverse'])+f' & {q.BC:.3f}'+r' \\')
(TEX/'si_cross_table_body.tex').write_text(r'''\begin{tabular}{llrrrrrrr}
\toprule
MOF & Gas & $\langle u_W\rangle_W$ & $\langle u_J\rangle_W$ & $\langle u_W\rangle_J$ & $\langle u_J\rangle_J$ & $D_{W\Vert J}$ & $D_{J\Vert W}$ & BC \\
\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule
\end{tabular}
''',encoding='utf8')
rows=[]
for a,r in z.iterrows():
    rows.append(f'{a} & {r.direct:.3f} & {r.redistribution:.3f} & [{r.redistribution_lo:.3f}, {r.redistribution_hi:.3f}] & {100*r.share:.1f} & {r.amplification:.2f} & '+('0.10--0.20' if (b.set_index('alias').loc[a, ['L_family_bracket_010_020','tangent_family_bracket_010_020']].ne('unresolved')).all() else 'Unresolved')+r' \\')
(TEX/'si_endpoint_table_body.tex').write_text(r'''\begin{tabular}{lrrrrrl}
\toprule
MOF & $D(1)$ & $R(1)$ & 95\% interval, $R(1)$ & Share (\%) & $e^{R(1)}$ & Joint bracket \\
\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule
\end{tabular}
''',encoding='utf8')
print('Validated 432 replay gates, 72 selectivity points, 144 gas/state summaries and 432 seed gas/state summaries.')
print('Figures and table bodies generated.')
