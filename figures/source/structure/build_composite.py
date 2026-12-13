"""Composite of authenticated archived VTK raster panels and exact CIF charge data.
Run from any directory. Requires numpy, Pillow, matplotlib. No VTK needed for composite.
Original render_cif.py included for independent molecular rerendering (VTK/Gemmi required).
"""
from pathlib import Path
import hashlib, json, csv
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
P=Path(__file__).resolve().parent
O=P.parents[2]/'generated/figures/structure'; O.mkdir(parents=True,exist_ok=True)
prov=json.loads((P/'render_provenance.json').read_text())
files={'M029':'DB0-m15_o100_o150_f0_fsc_repeat.cif','M085':'DB0-m15_o11_o30_jea_repeat.cif'}
COL={'Co': '#168C91', 'O': '#F00000', 'N': '#3050F8', 'C': '#52575C', 'H': '#FFFFFF'}
rows=[]; data={}; labels={}; qc={}
for m,fn in files.items():
 f=P/fn; s=prov['structures'][m]; assert hashlib.sha256(f.read_bytes()).hexdigest()==s['sha256']
 # CIF atom-site loop has six columns, documented in exact input.
 raw=f.read_text().split('_atom_type_partial_charge',1)[1]
 rec=[line.split() for line in raw.splitlines() if len(line.split())==6]
 data[m]={el:[] for el in COL}; labels[m]={el:[] for el in COL}
 for el,label,x,y,z,q in rec:
  data[m][el].append(float(q)); labels[m][el].append(label); rows.append([m,el,label,q])
 for el,qs in data[m].items(): assert qs==s['charges_by_element'].get(el,[])
 qs=np.array([float(r[-1]) for r in rows if r[0]==m]); assert len(qs)==sum(s['composition'].values()); assert np.isclose(np.sqrt(np.mean(qs**2)),s['rms_site_charge'])
with (O/'site_charges.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow(['MOF','element','site_label','assigned_partial_charge_e']); w.writerows(rows)
font='Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'Arimo'
plt.rcParams.update({'font.family':font,'font.size':8.5,'pdf.fonttype':42,'axes.linewidth':.65,'axes.unicode_minus':True,'savefig.facecolor':'white','mathtext.fontset':'stixsans'})
W,H=7.9,6.85
fig=plt.figure(figsize=(W,H),facecolor='white')
ink='#172c3c'; muted='#465968'; line='#cfdae2'; tint='#e8eff4'
def rect(x,y,w,h,fc,ec='none',lw=0):
 fig.add_artist(Rectangle((x/W,y/H),w/W,h/H,transform=fig.transFigure,facecolor=fc,edgecolor=ec,linewidth=lw,zorder=-2))
def txt(x,y,s,**kw): return fig.text(x/W,y/H,s,**kw)
def ax_at(x,y,w,h): return fig.add_axes([x/W,y/H,w/W,h/H])
def fline(x1,y1,x2,y2,**kw): fig.add_artist(Line2D([x1/W,x2/W],[y1/H,y2/H],transform=fig.transFigure,**kw))
# Common crop size and common physical scaling per view class, no stretching.
imgs={}; cropmeta={}
for kind in ['framework','local']:
 records=[]
 for m in files:
  im=Image.open(P/f'{m}_{kind}.png').convert('RGB'); a=np.asarray(im); yy,xx=np.where(np.min(a,axis=2)<245)
  b=(int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)); records.append((m,im,b))
 cw=max(b[2]-b[0] for _,_,b in records)+36; ch=max(b[3]-b[1] for _,_,b in records)+36
 for m,im,b in records:
  old=json.loads((P/'baseline_crop_and_scale.json').read_text())[m+'_'+kind]; x0,y0,x1,y1=old['crop_box_px']; cw,ch=x1-x0,y1-y0; assert x0<=b[0] and y0<=b[1] and x1>=b[2] and y1>=b[3], (m,kind,b,old)
  # White padding if crop extends beyond original canvas; molecular pixels unchanged.
  out=Image.new('RGB',(cw,ch),'white');out.paste(im,(-x0,-y0));imgs[m,kind]=out
  cropmeta[m+'_'+kind]={'original_size_px':im.size,'foreground_bbox_px':b,'crop_box_px':[x0,y0,x0+cw,y0+ch],'crop_size_px':[cw,ch]}

def render(m,kind,cx,cy,maxw,maxh,barx,bary,barA):
 im=imgs[m,kind]; w,h=im.size; factor=min(maxw/w,maxh/h); ww=w*factor; hh=h*factor
 ax=ax_at(cx-ww/2,cy-hh/2,ww,hh);ax.imshow(im,interpolation='none');ax.set_axis_off()
 scale=prov['overview_parallel_scale_A' if kind=='framework' else 'local_parallel_scale_A']; original_h=cropmeta[m+'_'+kind]['original_size_px'][1]; inches_per_A=factor*original_h/(2*scale); length=barA*inches_per_A
 fline(barx,bary,barx+length,bary,color=ink,lw=1.5,solid_capstyle='butt');txt(barx+length/2,bary+.065,f'{barA} Å',ha='center',va='bottom',fontsize=7.5,color=ink)
 cropmeta[m+'_'+kind].update({'inches_per_A':inches_per_A,'scale_bar_A':barA,'scale_bar_inches':length,'placement_inches':[cx-ww/2,cy-hh/2,ww,hh]})

# 2x3 aligned matrix; structure-first, descriptive comparison.
xs=[.20,2.85,4.82]; widths=[2.35,1.67,2.88]
for x,w,t in zip(xs,widths,['Framework','Co1 nearest donors','Assigned site charges']):
 rect(x,6.51,w,.25,tint); txt(x+.10,6.635,t,fontsize=9.6,fontweight='bold',color=ink,va='center')
for j,m in enumerate(files):
 top=6.38-j*3.10; bottom=top-2.83; s=prov['structures'][m];
 for k,(x,w) in enumerate(zip(xs,widths)):
  txt(x-.035,top-.045,'ABCDEF'[j*3+k],fontsize=12,fontweight='bold',color=ink,va='center')
 txt(xs[0]+.27,top-.10,m,fontsize=11.5,fontweight='bold',color=ink,va='center')
 txt(xs[1]+.27,top-.10,'4 O + 1 N' if j==0 else '4 O',fontsize=10.4,fontweight='bold',color=ink,va='center')
 txt(xs[2]+.27,top-.10,f'RMS = {s["rms_site_charge"]:.3f} e',fontsize=9.6,fontweight='bold',color=ink,va='center')
 # large common-scale framework views; scale bars occupy separate lower whitespace.
 render(m,'framework',xs[0]+widths[0]/2,top-1.45,2.15*1.10,2.17*1.10,xs[0]+.10,bottom+.085,5)
 # local molecular view, independent camera, equal scale across two rows
 render(m,'local',xs[1]+widths[1]/2,top-1.25,1.65*.78,1.65*.78,xs[1]+.10,bottom+.75,1)
 txt(xs[1]+widths[1]/2,bottom+.49,'Co1: '+f'+{s["Co1_charge"]:.3f} e',ha='center',fontsize=8.7,color=ink)
 txt(xs[1]+widths[1]/2,bottom+.25,'Cutoff: 2.50 Å',ha='center',fontsize=8,color=muted)
 # All CIF sites, exact x positions. Greedy deterministic vertical offsets, no x jitter.
 ax=ax_at(xs[2]+.47,bottom+.68,2.35,1.88)
 ax.set_xlim(-.77,1.19);ax.set_ylim(-.5,4.5);ax.set_yticks(range(5),[f'{el} ({len(data[m][el])})' for el in reversed(COL)]);ax.set_xticks([-.5,0,.5,1.0]);ax.tick_params(axis='both',labelsize=8.3,length=2.5,pad=3.5)
 ax.grid(axis='x',color='#e5e9ec',linewidth=.6);ax.axvline(0,color='#899ba7',ls='--',lw=.8);ax.set_axisbelow(True)
 ax.spines[['top','right']].set_visible(False); ax.spines[['bottom','left']].set_color('#697782')
 for yy,el in enumerate(reversed(COL)):
  qs=np.array(data[m][el]); placed=[]
  for idx in np.argsort(qs,kind='stable'):
   q=qs[idx]; offsets=[0]+[v for n in range(1,5) for v in (n*.105,-n*.105)]
   off=max(offsets,key=lambda o:min([((q-q0)/.042)**2+((o-o0)/.105)**2 for q0,o0 in placed] or [100])) if all(any(((q-q0)/.042)**2+((o-o0)/.105)**2<1 for q0,o0 in placed) for o in offsets) else next(o for o in offsets if all(((q-q0)/.042)**2+((o-o0)/.105)**2>=1 for q0,o0 in placed))
   placed.append((q,off))
  if placed:
   ax.scatter([q for q,o in placed],[yy+o for q,o in placed],s=9.5,c=COL[el],edgecolor=('#828c96' if el=='H' else 'white'),linewidth=(.55 if el=='H' else .25),zorder=3)
   ax.vlines(qs.mean(),yy-.34,yy+.34,color='#202a32',lw=1.15,zorder=2.8)
  else: ax.text(.20,yy,'absent',color=muted,fontsize=7.6,va='center')
 ax.set_xlabel('Assigned partial charge (e)',fontsize=8.8,labelpad=3)
 rect(xs[2]+.10,bottom+.025,widths[2]-.16,.29,'#f1f5f7')
 txt(xs[2]+.24,bottom+.17,f'Mean Co: +{s["mean_Co_charge"]:.3f} e',fontsize=8.6,color=ink,va='center')
 fline(xs[2]+1.82,bottom+.075,xs[2]+1.82,bottom+.265,color='#bfccd5',lw=.8)
 txt(xs[2]+1.96,bottom+.17,f'E: {s["E"]:.3f}',fontsize=8.6,color=ink,va='center')
 if j==0: fline(.20,bottom-.135,7.70,bottom-.135,color=line,lw=.8)
# concise shared legend; element colors correspond to render, H only in charge plots.
for k,(el,c) in enumerate(COL.items()):
 x=.35+k*.58
 fig.add_artist(Line2D([x/W],[.19/H],transform=fig.transFigure,marker='o',ms=5.8,ls='',mfc=c,mec=('#828c96' if el=='H' else 'none'),mew=.7));txt(x+.10,.19,el,fontsize=8,va='center')
fline(3.43,.12,3.43,.26,color='#202a32',lw=1.4);txt(3.52,.19,'Element mean',fontsize=8,va='center')
txt(7.70,.19,'2 × 2 × 2 cells; H hidden in views',fontsize=7.8,va='center',ha='right',color=muted)
for kind in ['framework','local']:
 assert np.isclose(cropmeta['M029_'+kind]['inches_per_A'],cropmeta['M085_'+kind]['inches_per_A'])
fig.savefig(O/'M029_M085_composite_final.pdf',dpi=600,metadata={'Title':'M029 and M085: CIF-derived framework and charge comparison','Subject':'Structural composite candidate; authenticated inputs; no generative imagery'})
fig.savefig(O/'M029_M085_composite_final.png',dpi=300)
plt.close(fig)
(O/'composite_qc.json').write_text(json.dumps({'font':font,'element_palette':COL,'source_cif_verified':True,'site_count':len(rows),'crop_and_scale':cropmeta,'figure_inches':[W,H],'limitations':'Rerendered from the authenticated CIFs with revised element colors only. Distance-inferred contacts. E historical charging increment.'},indent=2))
