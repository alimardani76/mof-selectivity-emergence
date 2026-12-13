from pathlib import Path
import fitz, math, io, collections, shutil
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ContentStream, NumberObject, FloatObject, NameObject, ArrayObject
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--data',type=Path,required=True);args=parser.parse_args()
SRC=args.source; OUT=args.output; OUT.mkdir(exist_ok=True,parents=True); DATA=args.data
REG='/usr/share/fonts/truetype/croscore/Arimo-Regular.ttf'; BOLD='/usr/share/fonts/truetype/croscore/Arimo-Bold.ttf'
fr=fitz.Font(fontfile=REG); fb=fitz.Font(fontfile=BOLD)
font_manager.fontManager.addfont(REG);font_manager.fontManager.addfont(BOLD)
plt.rcParams.update({'font.family':'Arimo','font.size':8,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','mathtext.fontset':'dejavusans'})
fitz.TOOLS.set_small_glyph_heights(True)
BLUE='#0072B2'; ORANGE='#D55E00'; GREEN='#009E73'; PURPLE='#CC79A7'
def rgb(s):return tuple(int(s[i:i+2],16)/255 for i in (1,3,5))
# Recolor only existing categorical colors. Keep continuous scales and molecular coloring intact.
color_map={
(55,117,168):BLUE,(57,121,166):BLUE,(52,111,157):BLUE,(40,107,136):BLUE,(54,90,130):BLUE,
(203,99,46):ORANGE,(201,98,43):ORANGE,(201,97,43):ORANGE,(209,138,66):ORANGE,
(0,126,128):GREEN,(0,127,131):GREEN,(22,140,145):GREEN,(0,127,132):GREEN,
(132,101,170):PURPLE,(196,138,0):'#B68A00',
(143,157,168):'#A8A8A8',(161,169,173):'#777777',(160,168,173):'#777777',
(232,240,241):'#F0F0F0',(232,240,242):'#F0F0F0',(231,240,241):'#F0F0F0',
(237,241,243):'#E5E5E5',(123,137,145):'#626262',(105,119,130):'#626262',(157,183,189):'#8C9DA3',
(20,42,56):'#000000',(24,51,69):'#000000',(20,43,58):'#000000',
}
def normalize_pdf(doc,name):
 # Stream-level color adjustments preserve all original coordinates and embedded glyphs.
 b=doc.tobytes(garbage=4,deflate=True);reader=PdfReader(io.BytesIO(b));writer=PdfWriter();writer.clone_document_from_reader(reader)
 visited=set(); skip_palette=('TOC' in name or 'figS8_' in name)
 def walk(res):
  if not res:return
  res=res.get_object(); ex=res.get('/ExtGState',{})
  if ex:
   for obj in ex.get_object().values():
    o=obj.get_object()
    if name.startswith('fig1_') and '/CA' in o and 0.025<=float(o['/CA'])<.19:o[NameObject('/CA')]=FloatObject(min(.24,float(o['/CA'])*1.30))
    if name.startswith(('fig2_','figS3_')) and '/ca' in o and .3<=float(o['/ca'])<.7:o[NameObject('/ca')]=FloatObject(min(.85,float(o['/ca'])*1.2))
  for obj in res.get('/XObject',{}).get_object().values() if res.get('/XObject') else []:
   o=obj.get_object()
   if o.get('/Subtype')!='/Form':continue
   key=id(o)
   if key in visited:continue
   visited.add(key);walk(o.get('/Resources',res));update(o)
 def update(obj):
  stream=obj.get_contents() if hasattr(obj,'get_contents') else ContentStream(obj,writer)
  if stream is None:return
  ops=[]; fill=([NumberObject(0)],b'g');stack=[];intext=False;stroke=None;lw=1.;dash=([ArrayObject(),NumberObject(0)],b'd');segments=0;
  line_styles={ (213,94,0):[4,2],(0,158,115):[1.2,1.8],(204,121,167):[4,1.5,1,1.5],(142,105,20):[6,2],(76,114,176):[3,1,1,1],(143,90,60):[2,2],(90,100,128):[6,1,1,1,1,1]} if name.startswith('figS5_') else {(196,138,0):[4,2],(132,101,170):[1.2,1.8],(201,97,43):[4,1.5,1,1.5]} if name.startswith('fig5_') else {(203,99,46):[4,2]} if name.startswith('fig4_') else {}
  for operands,op in stream.operations:
   if op==b'q':stack.append((fill,stroke,lw,dash))
   elif op==b'Q':
    if stack:fill,stroke,lw,dash=stack.pop()
   elif op==b'BT':intext=True
   elif op==b'ET':intext=False
   if op in (b'rg',b'RG') and len(operands)==3:
    key=tuple(round(float(x)*255) for x in operands)
    if op==b'RG':stroke=key
    val=None
    if not skip_palette:val=color_map.get(key)
    elif name.startswith('figS8_') and key in [(229,233,236),(232,239,242),(234,239,243),(234,240,243),(236,241,244),(231,239,242),(232,239,244)]:val='#FFFFFF'
    if val:operands=[FloatObject(x) for x in rgb(val)]
   if op in (b'G',b'K'):stroke=None
   if op==b'w':lw=float(operands[0])
   if op==b'd':dash=(operands,op)
   if op in (b'l',b'c'):segments+=1
   if op in (b'S',b's'):
    pat=line_styles.get(stroke)
    if pat and segments>=2 and ((name.startswith('figS5_') and .85<=lw<=1.05) or (name.startswith('fig5_') and 1.4<=lw<=1.6) or (name.startswith('fig4_') and 1.7<=lw<=1.9)):
     ops.append(([ArrayObject([FloatObject(x) for x in pat]),NumberObject(0)],b'd'));ops.append((operands,op));ops.append(dash);segments=0;continue
   if op in (b'S',b's',b'f',b'f*',b'F',b'B',b'B*',b'b',b'b*',b'n'):segments=0
   if op in (b'rg',b'g',b'k',b'sc',b'scn',b'cs'):fill=(operands,op)
   if op in (b'Tj',b'TJ',b"'",b'"') and intext:
    ops.append(([NumberObject(0)],b'g'));ops.append((operands,op));ops.append(fill if fill[0] else ([NumberObject(0)],b'g'));continue
   ops.append((operands,op))
  stream.operations=ops
  if hasattr(obj,'replace_contents'):obj.replace_contents(stream)
  else:obj.set_data(stream.get_data())
 for p in writer.pages:walk(p.get('/Resources'));update(p)
 o=io.BytesIO();writer.write(o);return fitz.open('pdf',o.getvalue())
def spans(p):return [s for b in p.get_text('dict')['blocks'] if 'lines'in b for l in b['lines'] for s in l['spans'] if s['text'].strip()]
def addtext(p,text,x,y,size=8.5,bold=False,center=False,right=False):
 f=fb if bold else fr; alias='ArimoB' if bold else 'ArimoR';p.insert_font(fontname=alias,fontfile=BOLD if bold else REG)
 if center:x-=f.text_length(text,fontsize=size)/2
 if right:x-=f.text_length(text,fontsize=size)
 p.insert_text((x,y),text,fontsize=size,fontname=alias,color=(0,0,0),overlay=True)
def erase(p,rects):
 for r in rects:p.add_redact_annot(fitz.Rect(r),fill=False,cross_out=False)
 if rects:p.apply_redactions(images=0,graphics=0,text=0)
def replaces(p,changes):
 # Each tuple is an exact text span and optional replacement location.
 ss=spans(p); work=[]
 for s in ss:
  t=s['text'].strip()
  if t not in changes:continue
  val=changes[t]; val=(val,) if isinstance(val,str) else val
  txt=val[0];x,y=s['origin'];sz=s['size'];bold=False
  if len(val)>1 and val[1] is not None:x=val[1]
  if len(val)>2 and val[2] is not None:y=val[2]
  if len(val)>3 and val[3] is not None:sz=val[3]
  if len(val)>4:bold=val[4]
  r=fitz.Rect(s['bbox']);work.append((r,txt,x,y,sz,bold))
 erase(p,[r for r,*_ in work]);
 for _,txt,x,y,sz,b in work:
  if txt:addtext(p,txt,x,y,sz,b)
def setletters(p,letters,locations=None):
 ss=spans(p);found=[s for s in ss if s['text'].strip() in letters and ('Bold'in s['font'] or s['size']>=10)]
 if not found:return
 erase(p,[s['bbox'] for s in found]); done=set()
 for s in found:
  t=s['text'].strip()
  if t in done:continue
  done.add(t);x,y=s['origin'];x,y=locations.get(t,(x,y)) if locations else (x,y);addtext(p,t,x,y,10.5,True)
def hatched(p,rect,kind,spacing=4.4):
 r=fitz.Rect(rect)
 if r.width<.7 or r.height<.7:return
 # Clip hatch lines analytically to the rectangular bars. No coordinate changes.
 for sign in ([1,-1] if kind=='cross' else [1]):
  for c in np.arange(-r.height,r.width+spacing,spacing):
   # x = c + y, or its reflection.
   ya=max(0,-c);yb=min(r.height,r.width-c)
   if yb<=ya:continue
   x1=c+ya;x2=c+yb
   if sign<0:x1,x2=r.width-x1,r.width-x2
   p.draw_line((r.x0+x1,r.y0+ya),(r.x0+x2,r.y0+yb),color=(0,0,0),width=.33,stroke_opacity=.72,overlay=True)
 p.draw_rect(r,color=(0,0,0),width=.38,overlay=True)
def hatchbars(p, mapping, minw=1,minh=1,region=None):
 ds=p.get_drawings()
 for d in ds:
  r=d['rect'];f=d['fill'];
  if not f or len(d['items'])!=1 or d['items'][0][0]!='re':continue
  if r.width<minw or r.height<minh or region and not fitz.Rect(region).contains(r):continue
  key=tuple(round(v*255) for v in f)
  if key in mapping:
   k=mapping[key]
   if k=='solid':p.draw_rect(r,color=(0,0,0),width=.38)
   else:hatched(p,r,k)
def fromfig(fig):
 b=io.BytesIO();fig.savefig(b,format='pdf');plt.close(fig);return fitz.open('pdf',b.getvalue())
def save(doc,path):doc.save(path,garbage=4,deflate=True);doc.close()
def compose(doc,clips,width,height):
 out=fitz.open();p=out.new_page(width=width,height=height)
 for clip,dest in clips:p.show_pdf_page(fitz.Rect(dest),doc,0,clip=fitz.Rect(clip),keep_proportion=False)
 return out
for f in sorted(SRC.glob('*.pdf')):
 name=f.name;src=fitz.open(f);p=src[0];w,h=p.rect.width,p.rect.height
 # Figure 1: align whole original panels by 3.2 pt, remove original overlaid labels before inserting a single identifier.
 if name.startswith('fig1_'):
  # Crops retain all plotted values and tick text; shift B down 3.2 pt.
  replaces(p,{'-0.21':('−0.21',None,139.0,8.5,False),'2.34':('2.34',None,77.0,8.5,False),'2.71':('2.71',None,67.0,8.5,False)})
  d=compose(src,[((0,24,234,h),(0,24,234,h)),((234,22,w,h),(234,25.2,w,h+3.2))],w,h+4)
  q=d[0];addtext(q,'A',31.5,20.3,10.5,True);addtext(q,'B',268.2,20.3,10.5,True)
 elif name.startswith('fig7_'):
  d=src;replaces(p,{'A  Preference near reversal':('Preference near reversal',60,10.6,9,False),'B  Endpoint decomposition':('Endpoint decomposition',289,10.6,9,False),'7.6%':('7.6%',479.8,None,8,False)})
  addtext(p,'A',44.9,10.6,10.5,True);addtext(p,'B',273.4,10.6,10.5,True)
 elif name.startswith('fig6_'):
  # Main Fig. 3. Reconstruct B using the exact archived paired intervals. Preserve A's original data and axes.
  d=fitz.open();q=d.new_page(width=w,height=h)
  q.show_pdf_page(fitz.Rect(0,27,245,214.5),src,0,clip=fitz.Rect(0,27,245,214.5),keep_proportion=False)
  addtext(q,'A',34.6,20,10.5,True);addtext(q,'Charge-first molecular preference',56.2,20,8.7)
  v=pd.read_csv(DATA/'charge_sensitivity/contrast_outcomes.csv').query('quantity == "I"').set_index('alias').loc[['M084','M085','M089','M029','M171']]
  fig=plt.figure(figsize=(223/72,h/72),facecolor='white');ax=fig.add_axes([56/223,(h-186.62)/h,159/223,(186.62-29.95)/h]);ax.axvline(0,color='#555555',lw=.8,ls='--',zorder=0);ax.grid(axis='x',color='#DADADA',lw=.45);ax.set_axisbelow(True)
  for i,(n,r) in enumerate(v.iterrows()):
   x=r.paired_difference;lim=n in ('M084','M085');c='#606060' if lim else BLUE
   ax.errorbar(x,i,xerr=[[x-r.paired_family95_lower],[r.paired_family95_upper-x]],fmt='o',ms=4.7,capsize=2,color=c,mfc='white' if lim else c,mew=.9,lw=1.2)
  ax.set_yticks(range(5),[n+('*' if n in ('M084','M085') else '') for n in v.index]);ax.set_ylim(4.6,-.6);ax.set_xlim(-1.4,1.4);ax.set_xticks([-1,-.5,0,.5,1]);ax.tick_params(axis='y',length=0,pad=3);ax.set_xlabel(r'$\Delta I=I_{\mathrm{EQeq}}-I_{\mathrm{REPEAT}}$',fontsize=8.5,labelpad=3);ax.spines['left'].set_visible(False)
  panel=fromfig(fig);q.show_pdf_page(fitz.Rect(245,0,w,h),panel,0);panel.close()
  addtext(q,'B',258,20,10.5,True);addtext(q,'Charge-model dependence of nonadditivity',278,20,8.7)
  addtext(q,'* Full-state sampling limited',301,224,7.5)
 elif name.startswith('fig2_'):
  # Main Figure 4. Slightly widen middle gutter without scaling data axes.
  replaces(p,{'M045/M154':('M045/M154',370.3,57.8,7.5,False),'M191/M199':('M191/M199',315.8,134.2,7.5,False),'ρ = −0.099':('ρ = −0.099',51.9,41.2,8.3,False)})
  setletters(p,'AB',{'A':(31.4,17),'B':(264.0,17)})
  d=compose(src,[((0,0,235,h),(0,0,235,h)),((235,0,w,h),(247,0,w+12,h))],w+12,h)
  # Original B identifier touched the top tick; restore its complete text at its original right anchor.
  q=d[0];replaces(q,{'5':''})
 elif name.startswith('fig3_'):
  d=src;setletters(p,'AB');replaces(p,{'0.93':('0.93',415.0,None,7.8,False),'0.99':('0.99',415.0,None,7.8,False)});hatchbars(p,{(55,117,168):'solid',(203,99,46):'diag',(0,126,128):'cross'})
 elif name.startswith('fig4_'):
  # Main Figure 6. Original A/B and their numerical results remain untouched. Redesign lower row from cohort tables.
  d=fitz.open();q=d.new_page(width=w,height=382)
  q.show_pdf_page(fitz.Rect(0,0,w,246),src,0,clip=fitz.Rect(0,0,w,246),keep_proportion=False)
  hatchbars(q,{(55,117,168):'solid',(203,99,46):'diag'},minw=3,minh=1,region=(260,0,w,246))
  # Panel C: compact ruled scientific table.
  addtext(q,'C',23.9,264,10.5,True);addtext(q,'Matched-framework contrast',44,264,9)
  x0,x1=24,224; y0=275
  for y in [y0,y0+18,y0+82]:q.draw_line((x0,y),(x1,y),color=(0,0,0),width=.55)
  addtext(q,'Quantity',x0+3,y0+12,8);addtext(q,'Value',x1-3,y0+12,8,right=True)
  for i,(label,val) in enumerate([('Standardized geometric distance','0.258'),('Absolute WCA log-selectivity difference','0.00574'),('Charging increment difference','1.860')]):
   y=y0+33+i*20;addtext(q,label,x0+3,y,7.8);addtext(q,val,x1-3,y,8,right=True)
  # Panel D: exact unrounded ratios for positions, rounded labels as published.
  a=pd.read_csv(DATA/'m085_sampling/M085_M029_contrast.csv').set_index('cohort'); vals=[a.loc[k,'ratio_of_charging_enhancement_factors'] for k in ['original50k_n3','followup50k_n6','later50k_n3']];pool=math.exp((3*a.loc['original50k_n3','E_difference']+6*a.loc['followup50k_n6','E_difference'])/9);vals=[vals[0],vals[1],pool,vals[2]]
  addtext(q,'D',251.9,264,10.5,True);addtext(q,'Sensitivity to independent sampling',270,264,8.8)
  # Cohort names remain legible and actual dot positions use the verified estimates.
  fig=plt.figure(figsize=(218/72,108/72),facecolor='white');ax=fig.add_axes([.51,.25,.44,.69]);ax.set_axisbelow(True);ax.grid(axis='x',color='#DDDDDD',lw=.45);ax.spines['left'].set_visible(False)
  for i,val in enumerate(vals):ax.plot(val,i,'o',color=BLUE,ms=4.8,mfc='white' if i==2 else BLUE,mew=1);ax.annotate(f'{val:.2f}×',(val,i),xytext=(5,0),textcoords='offset points',ha='left',va='center',fontsize=7.8)
  ax.set_xlim(5.35,6.8);ax.set_xticks([5.5,6.0,6.5]);ax.set_ylim(3.6,-.6);ax.set_yticks(range(4),['Original (3 runs)','Independent (6 runs)','Combined (9 runs)','Additional (3 runs)']);ax.tick_params(axis='y',length=0,pad=3,labelsize=7.4);ax.set_xlabel('Enhancement ratio',fontsize=8,labelpad=2)
  afig=fromfig(fig);q.show_pdf_page(fitz.Rect(236,270,w,378),afig,0);afig.close()
 elif name.startswith('fig5_'):
  d=src;setletters(p,'ABC');replaces(p,{'ρ = −0.797':('ρ = −0.797',None,None,8.3,False),'ρ = 0.905':('ρ = 0.905',None,None,8.3,False)})
 elif name.startswith('figS1_'):
  d=src;replaces(p,{'Registered SE (×10⁻³)':'Standard error (×10⁻³)'});setletters(p,'AB')
 elif name.startswith('figS2_'):
  d=src;setletters(p,'AB');hatchbars(p,{(203,99,46):'diag',(55,117,168):'solid'},minw=.7,minh=.7,region=(280,10,w,h))
 elif name.startswith('figS3_'):
  d=src;setletters(p,'ABC')
 elif name.startswith('figS4_'):
  d=src;replaces(p,{'55 distinct frameworks across the three top-24 sets':('55 frameworks across the three top-24 sets',105,15.4,9.2,False),'Teal: included    |    WCA/LJ overlap 0    |    LJ/full overlap 17':('Filled cells: included   |   WCA/LJ overlap 0   |   LJ/full overlap 17',72,423.8,8.5,False)})
 elif name.startswith('figS5_'):
  d=src;replaces(p,{'A  Neutral path (pointwise intervals)':('Neutral path (pointwise intervals)',56,10.6,9,False),'Low-coupling detail':('Low-coupling detail',300.8,10.6,9,False),'B  Four-state nonadditivity':('Four-state nonadditivity',56,227.7,9,False)});addtext(p,'A',39.5,10.6,10.5,True);addtext(p,'B',39.5,227.7,10.5,True)
 elif name.startswith('figS6_'):
  d=src;setletters(p,'ABCD')
  # Vertical axis text is left untouched to preserve math layout.
 elif name.startswith('figS7_'):
  d=src;replaces(p,{'Fresh seed suffix (20261114xx)':('Independent replicate (seed suffix)',184,196.1,9,False),'Fresh 6-seed geometric mean':'Independent 6-seed geometric mean','New runs; native 95% halfwidth':'Independent runs; native 95% halfwidth'})
 elif name.startswith('figS8_'):
  d=src;setletters(p,'ABCDEF');
  # Header-band fills are lightened in normalize_pdf; molecular atom colors are unchanged.
 elif name.startswith('figS9_'):
  d=src;setletters(p,'AB'); # extend right margin to maintain annotation clearance
  d2=compose(src,[((0,0,w,h),(0,0,w,h))],w+10,h);d=d2
 elif name.startswith('figS10_'):
  d=src;setletters(p,'AB');replaces(p,{'Historical Widom':'Widom insertion'});hatchbars(p,{(143,157,168):'solid',(22,140,145):'diag',(54,90,130):'cross'},minw=4,minh=1.3)
 elif name.startswith('figS11_'):
  d=src;setletters(p,'AB');hatchbars(p,{(143,157,168):'solid',(22,140,145):'diag'},minw=5,minh=3)
 elif name.startswith('TOC_'):
  d=src;replaces(p,{'M085':('Cobalt-based MOF',2.2,8.8,7.7,True),'Rigid MOF':('Representative framework',1.5,119,6.8,False)})
 else:d=src
 # Preserve original embedded scientific fonts and math runs.
 out=normalize_pdf(d,name)
 if name.startswith('fig2_'):
  q=out[0]; tw=fitz.TextWriter(q.rect);tw.append((267.395,28.383),'0.25',font=fr,fontsize=8.3);tw.write_text(q,color=(0,0,0))
 try:out.subset_fonts()
 except Exception:pass
 save(out,OUT/name)
 if d is not src:d.close()
 src.close();print('done',name,flush=True)

# Export submission-ready alternatives from the final TOC PDF.
from PIL import Image
with fitz.open(OUT / 'TOC_interaction_stages.pdf') as toc:
    page = toc[0]
    pix = page.get_pixmap(dpi=600, alpha=False)
    pix.save(OUT / 'Graphical_Abstract_TOC.png')
    Image.open(OUT / 'Graphical_Abstract_TOC.png').save(OUT / 'Graphical_Abstract_TOC.tif', compression='tiff_lzw', dpi=(600, 600))
    (OUT / 'Graphical_Abstract_TOC.svg').write_text(page.get_svg_image(), encoding='utf-8')
