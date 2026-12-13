"""Preserve baseline REPEAT panel A; replace redundant shortlist panel with paired EQeq contrasts."""
import argparse
from io import BytesIO
import fitz, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ap=argparse.ArgumentParser(); ap.add_argument('--baseline',required=True); ap.add_argument('--contrasts',required=True); ap.add_argument('--output',required=True); a=ap.parse_args()
d=pd.read_csv(a.contrasts).query('quantity == "I"').set_index('alias').loc[['M084','M085','M089','M029','M171']]
with fitz.open(a.baseline) as src:
    page=src[0]; w,h=page.rect.width,page.rect.height; cut=245; W=w-cut
    fig=plt.figure(figsize=(W/72,h/72),facecolor='white'); c='#142b3a'; fig.text(0.06,0.92,'B',fontsize=12,fontweight='bold',color=c);fig.text(.15,.923,'Charge-model nonadditivity change',fontsize=8.7,fontweight='bold',color=c)
    ax=fig.add_axes([.25,.19,.70,.65]); ax.axvline(0,color='#9ca3af',lw=.8,ls='--',zorder=0); ax.grid(axis='x',color='#d9e0e5',lw=.5);ax.set_axisbelow(True)
    for i,(name,r) in enumerate(d.iterrows()):
        x=r.paired_difference;lo=r.paired_family95_lower;hi=r.paired_family95_upper;resolved=name not in ('M084','M085');color='#346f9d' if resolved else '#9a9a9a';ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt='o',ms=4.8,capsize=2,color=color,markerfacecolor=color if resolved else 'white',markeredgewidth=.9,lw=1.2)
    ax.set_yticks(range(5),[name+('*' if name in ('M084','M085') else '') for name in d.index],fontsize=8);ax.invert_yaxis();ax.set_ylim(4.6,-.6);ax.set_xlim(-1.4,1.4);ax.set_xticks([-1.0,-.5,0,.5,1.0]);ax.tick_params(axis='x',labelsize=8);ax.tick_params(axis='y',length=0);ax.set_xlabel(r'$\Delta I=I_{\mathrm{EQeq}}-I_{\mathrm{REPEAT}}$',fontsize=8.5,labelpad=3);ax.spines[['top','right','left']].set_visible(False);fig.text(.25,.025,'* Full-state sampling limited',fontsize=7.6,color='#555555');
    buf=BytesIO();fig.savefig(buf,format='pdf');plt.close(fig);buf.seek(0)
    with fitz.open('pdf',buf.read()) as dfig:
        out=fitz.open();p=out.new_page(width=w,height=h);p.show_pdf_page(fitz.Rect(0,0,cut,h),src,0,clip=fitz.Rect(0,0,cut,h));p.show_pdf_page(fitz.Rect(cut,0,w,h),dfig,0);out.save(a.output,garbage=4,deflate=True);out.close()
