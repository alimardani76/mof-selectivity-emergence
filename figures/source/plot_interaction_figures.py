"""Regenerate the three P2 figure replacements from fixed P1 CSVs; no fitting."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np, pandas as pd
root=Path(__file__).resolve().parents[2]; d=root/'data/derived'; f=root/'generated/figures'; f.mkdir(parents=True,exist_ok=True)
p=pd.read_csv(d/'population.csv').set_index('alias'); q=pd.read_csv(d/'pairs.csv.gz'); ext=pd.read_csv(d/'external_screened_pairs_diagnostic.csv'); sw=pd.read_csv(d/'switching.csv').set_index('alias')
plt.rcParams.update({'font.size':8.3,'axes.labelsize':8.5,'axes.titlesize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#333333','axes.linewidth':.7,'xtick.major.size':3,'ytick.major.size':3,'pdf.fonttype':42,'font.family':'DejaVu Sans','legend.fontsize':7.5,'figure.facecolor':'white'})
ink='#183345'; teal='#007f83'; orange='#c9612b'; blue='#3979a6'; grey='#a0a8ad'
def panel(ax,letter): ax.text(-.12,1.075,letter,transform=ax.transAxes,fontsize=11,weight='bold',color=ink,va='top')
def grid(ax): ax.grid(axis='y',color='#e8edf0',lw=.65);ax.set_axisbelow(True)
# Fig 2: preserve A's scientific content; replace redundant ratio histogram with dual match.
fig,(a,b)=plt.subplots(1,2,figsize=(6.5,3.2),gridspec_kw={'width_ratios':[1,1.15]});fig.subplots_adjust(left=.10,right=.98,bottom=.18,top=.89,wspace=.47)
s=a.scatter(p.A,p.E,c=p.F,s=9,cmap='viridis',edgecolors='none'); cb=fig.colorbar(s,ax=a,pad=.025,aspect=26);cb.set_label('Full ln S',fontsize=7.5);cb.ax.tick_params(labelsize=7)
a.set(xlabel='LJ–WCA increment, A',ylabel='Charging increment, E');a.text(.04,.94,'ρ = −0.099',transform=a.transAxes,weight='bold',va='top');panel(a,'A')
sel=q[q.dual & q.screened].copy(); assert len(sel)==231
b.scatter(sel[['abs_J','abs_F']].max(axis=1),sel.abs_W,color='#9db7bd',s=9,alpha=.65,linewidths=0)
for i,j,col,mark,off in [('M045','M154',orange,'D',(5,-11)),('M191','M199',teal,'s',(5,5))]:
 r=sel[(sel.i==i)&(sel.j==j)].iloc[0]; x=max(r.abs_J,r.abs_F); y=r.abs_W;b.scatter(x,y,s=32,marker=mark,color=col,edgecolor='white',linewidth=.5,zorder=3);b.annotate(f'{i}/{j}',(x,y),xytext=off,textcoords='offset points',fontsize=7,color=col,weight='bold')
b.axhline(sel.abs_W.median(),ls='--',lw=.8,color=ink,alpha=.7); b.axvline(.05,ls=':',lw=.8,color=grey);b.set(xlim=(0,.053),ylim=(0,.25),xlabel='max(|ΔLJ|, |Δfull|)',ylabel='|ΔWCA| (log units)');b.set_xticks([0,.01,.02,.03,.04,.05]);b.text(.03,.97,'231 screened pairs',transform=b.transAxes,va='top',fontsize=7.5);grid(b);panel(b,'B');fig.savefig(f/'fig2_mechanism_diversity.pdf');plt.close(fig)
# Fig 5: exact ranks from original cohort, replace qualitative category labels with trajectories.
fig=plt.figure(figsize=(6.5,6.35));gs=fig.add_gridspec(2,2,height_ratios=[1,1.05]);fig.subplots_adjust(left=.12,right=.96,bottom=.16,top=.93,wspace=.36,hspace=.40)
a=fig.add_subplot(gs[0,0]);b=fig.add_subplot(gs[0,1]);c=fig.add_subplot(gs[1,:]);
for ax,x,y,col,rho,xlab,ylab,letter in [(a,'W_rank','J_rank',orange,'−0.797','WCA rank','LJ-only rank','A'),(b,'J_rank','F_rank',teal,'0.905','LJ-only rank','Full rank','B')]:
 ax.scatter(p[x],p[y],color=col,s=9,alpha=.7,linewidths=0);ax.plot([1,238],[1,238],ls='--',lw=.8,color=grey);ax.set(xlim=(0,240),ylim=(0,240),xlabel=xlab+' (1 = best)',ylabel=ylab);ax.set_xticks([1,50,100,150,200]);ax.set_yticks([1,50,100,150,200]);ax.text(.07,.95,'ρ = '+rho,transform=ax.transAxes,weight='bold',va='top');panel(ax,letter)
for alias,col,m in [('M201','#c48a00','o'),('M104','#8465aa','s'),('M223',orange,'^'),('M084',blue,'D')]:
 ranks=p.loc[alias,['W_rank','J_rank','F_rank']].astype(int).tolist();c.plot([0,1,2],ranks,marker=m,lw=1.5,ms=4,color=col,label=f'{alias} ({ranks[0]}/{ranks[1]}/{ranks[2]})')
c.set(xlim=(-.08,2.08),ylim=(245,-6),ylabel='Rank (1 = best)');c.set_xticks([0,1,2],['WCA','LJ-only','Full']);c.set_yticks([1,50,100,150,200,238]);grid(c);panel(c,'C');c.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,frameon=False,columnspacing=1.8);fig.savefig(f/'fig5_ranking_consequences.pdf');plt.close(fig)
# Fig 6: charge-first signs; original composition results are preserved in Fig S3 and SI tables.
fig,(a,b)=plt.subplots(1,2,figsize=(6.5,3.2),gridspec_kw={'width_ratios':[1.18,1]});fig.subplots_adjust(left=.12,right=.97,bottom=.19,top=.87,wspace=.40)
order=['M084','M085','M089','M002','M192','M043','M029','M171'];s=sw.loc[order];ys=np.arange(len(s));
for y,(alias,r) in zip(ys,s.iterrows()):
 color=teal if r.L01_family16_lo>0 else blue if r.L01_family16_hi<0 else grey
 a.errorbar(r.L01,y,xerr=[[r.L01-r.L01_family16_lo],[r.L01_family16_hi-r.L01]],fmt='o',color=color,ms=4,capsize=2,lw=1.2)
a.axvline(0,color=ink,ls='--',lw=.8);a.set(yticks=ys,yticklabels=order,ylim=(7.6,-.6),xlim=(-.92,.44),xlabel='Charged-repulsive ln S (L₀₁)');a.set_xticks([-.8,-.4,0,.4]);a.set_title('Charge-first preference',loc='left',pad=8);panel(a,'A');a.text(.02,-.22,'Joint 16-endpoint intervals',transform=a.transAxes,fontsize=7,color='#505e66');
b.barh([0,1],[0,17],color=teal,height=.42,label='Retained');b.barh([0,1],[24,7],left=[0,17],color=orange,height=.42,label='Replaced');b.set(yticks=[0,1],yticklabels=['WCA → LJ','LJ → full'],ylim=(1.65,-.65),xlim=(0,24),xlabel='Top-24 entries (point estimates)');b.set_xticks([0,6,12,18,24]);b.set_title('Shortlist turnover',loc='left',pad=8);b.text(12,0,'0 retained / 24 replaced',ha='center',va='center',fontsize=7.3,color='white',weight='bold');b.text(8.5,1,'17',ha='center',va='center',color='white',weight='bold');b.text(20.5,1,'7',ha='center',va='center',color='white',weight='bold');b.legend(loc='lower center',bbox_to_anchor=(.5,-.28),frameon=False,ncol=2,fontsize=7);panel(b,'B');fig.savefig(f/'fig6_family_and_shortlist.pdf');plt.close(fig)
