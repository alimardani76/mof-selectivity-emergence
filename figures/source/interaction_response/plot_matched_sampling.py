"""Preserve baseline panels A-C; regenerate panel D from native cohort CSV."""
import argparse
from pathlib import Path
import fitz, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO
import math
ap=argparse.ArgumentParser(); ap.add_argument('--baseline',required=True); ap.add_argument('--native',required=True); ap.add_argument('--output',required=True); a=ap.parse_args()
d=pd.read_csv(a.native).set_index('cohort'); vals=[d.loc[k,'ratio_of_charging_enhancement_factors'] for k in ['original50k_n3','followup50k_n6','later50k_n3']]; combined=math.exp((3*d.loc['original50k_n3','E_difference']+6*d.loc['followup50k_n6','E_difference'])/9)
with fitz.open(a.baseline) as src:
    page=src[0]; w,h=page.rect.width,page.rect.height; cut=300
    fig=plt.figure(figsize=(w/72,(h-cut)/72),facecolor='white'); c='#142b3a'; fig.text(6/w,0.78,'D',fontsize=12,fontweight='bold',color=c); fig.text(45/w,.78,'Electrostatic enhancement ratio: M085 sampling sensitivity',fontsize=8.5,fontweight='bold',color=c)
    for x,v,label in zip([45,148,251,354],[vals[0],vals[1],combined,vals[2]],['Original (3)','Earlier (6)','Combined (9)','Later (3)']):
        fig.text(x/w,.40,f'{v:.2f}×',fontsize=12.5,fontweight='bold',color=c);fig.text(x/w,.16,label,fontsize=8,color='black')
    buf=BytesIO();fig.savefig(buf,format='pdf');plt.close(fig);buf.seek(0)
    with fitz.open('pdf',buf.read()) as dfig:
        out=fitz.open();p=out.new_page(width=w,height=h);p.show_pdf_page(fitz.Rect(0,0,w,cut),src,0,clip=fitz.Rect(0,0,w,cut));p.show_pdf_page(fitz.Rect(0,cut,w,h),dfig,0);out.save(a.output,garbage=4,deflate=True);out.close()
