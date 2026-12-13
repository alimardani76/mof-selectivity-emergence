"""Render a vector TOC from the authenticated M085 structure and verified state signs.
Dependencies: Python 3, gemmi, numpy, scipy, cairosvg, Pillow. No simulations or optimization.
Run from this directory: python draw_toc.py
"""
from pathlib import Path
import itertools, csv, json, hashlib, math
import numpy as np
import gemmi
from scipy.spatial import cKDTree
import cairosvg
from PIL import Image
from xml.sax.saxutils import escape
P=Path(__file__).resolve().parent
O=P.parents[2]/'generated/figures/toc'; O.mkdir(parents=True,exist_ok=True)
W,H=234,126
s=gemmi.read_small_structure(str(P/'M085.cif'))
assert len(s.sites)==54 and s.spacegroup_hm.replace(' ','')=='P1'
with (P/'switching.csv').open() as f: r=next(row for row in csv.DictReader(f) if row['alias']=='M085')
assert float(r['L00'])<0 and float(r['L01'])>0 and float(r['L10'])>0 and float(r['L11'])>0
assert float(r['L00_family16_hi'])<0 and float(r['L01_family16_lo'])>0
models={g:json.loads((P/(g+'.json')).read_text()) for g in ['CO2','N2']}
# Actual guest-site separations, with charge-only N2 center omitted in the molecular icon.
assert [x[0] for x in models['CO2']['pseudoAtoms']]==['O_co2','C_co2','O_co2']
assert [x[0] for x in models['N2']['pseudoAtoms']]==['N_n2','N_com','N_n2']
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="3.25in" height="1.75in" viewBox="0 0 {W} {H}">', '<title>Henry-law preference along two interaction pathways: M085</title>', '<desc>Actual CIF-derived rigid framework. Guest icons denote the preferred gas, not positions or population. Both potential switching paths terminate at the same charged Lennard-Jones state.</desc>', '<rect width="234" height="126" fill="white"/>']
def line(x1,y1,x2,y2,stroke='#343c43',sw=.8,extra=''):
    svg.append(f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round" {extra}/>')
def circle(x,y,r,fill,stroke='none',sw=.2):
    svg.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r:.3f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def text(x,y,t,size=7.7,color='#202d35',weight='400',anchor='middle',extra=''):
    svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}" {extra}>{escape(t)}</text>')
def arrow(x1,y1,x2,y2,color):
    line(x1,y1,x2,y2,color,1.15)
    dx,dy=x2-x1,y2-y1; d=math.hypot(dx,dy); dx/=d;dy/=d
    a=(x2-4.2*dx+2.0*dy,y2-4.2*dy-2.0*dx);b=(x2-4.2*dx-2.0*dy,y2-4.2*dy+2.0*dx)
    svg.append(f'<path d="M {x2} {y2} L {a[0]:.3f} {a[1]:.3f} L {b[0]:.3f} {b[1]:.3f} Z" fill="{color}"/>')
# Crystal fragment, periodic replicas, H hidden, inferred contacts restricted by distance.
# Orthographic direction near the crystallographic b axis; 9-degree tilt shows depth.
mat=np.array(s.cell.orth.mat.tolist()); sites=[a for a in s.sites if a.element.name!='H']
f0=np.array([[a.fract.x,a.fract.y,a.fract.z] for a in sites]); e0=[a.element.name for a in sites]
center=np.array([.5,.5,.5]); bounds=np.array([1.48,1.65,1.48]); f=[]; elems=[]
for t in itertools.product(range(-2,3),repeat=3):
    for v,e in zip(f0+t,e0):
        if np.all(abs(v-center)<=bounds/2): f.append(v); elems.append(e)
xyz=np.array(f)@mat.T
z=mat[:,1]/np.linalg.norm(mat[:,1]); x=mat[:,0]-z*np.dot(mat[:,0],z);x/=np.linalg.norm(x); y=np.cross(z,x)
ang=math.radians(9); z,y=np.cos(ang)*z+np.sin(ang)*y,np.cos(ang)*y-np.sin(ang)*z
proj=xyz@np.array([x,y,z]).T
# rotate 90 degrees for portrait aspect while preserving coordinates
xy=proj[:,[1,0]].copy(); xy[:,0]*=-1
extent=xy.max(0)-xy.min(0); scale=min(73/extent[0],93/extent[1]); xy=(xy-(xy.max(0)+xy.min(0))/2)*scale+np.array([42,59]); depth=(proj[:,2]-proj[:,2].min())/(np.ptp(proj[:,2]))
# use restrained depth cues; bonds are drawn from projected real coordinate pairs.
def blend(h,w):
    v=np.array([int(h[i:i+2],16) for i in [1,3,5]]);v=np.round(v*(1-w)+255*w).astype(int);return '#'+''.join(f'{i:02x}' for i in v)
objects=[];n_bonds=0
for i,j in cKDTree(xyz).query_pairs(2.5):
    d=np.linalg.norm(xyz[i]-xyz[j]); a,b=elems[i],elems[j]
    # Only C-C / C-O covalent-distance connections and Co-O contacts.
    ok=(set([a,b])=={'Co','O'} and 1.65<=d<=2.5) or ((a,b) in [('C','C'),('C','O'),('O','C')] and 1.05<=d<=1.75)
    if ok: objects.append(((depth[i]+depth[j])/2,'bond',i,j));n_bonds+=1
connected={i for _,kind,i,j in objects if kind=='bond'} | {j for _,kind,i,j in objects if kind=='bond'}
for i in sorted(connected):objects.append((depth[i]+.001,'atom',i,None))
for d,kind,i,j in sorted(objects):
    fade=.30*(1-d)
    if kind=='bond': line(*xy[i],*xy[j],blend('#66737b',fade),.75)
    else:
        col={'Co':'#167e83','O':'#c7483e','C':'#536168'}[elems[i]]; rad={'Co':2.05,'O':1.28,'C':.91}[elems[i]]
        circle(*xy[i],rad,blend(col,fade),'white',.13)
# simple framework label; no structural/transport claims
text(42,8.8,'M085',8.8,weight='600')
text(42,119,'Rigid MOF',7.6,color='#45555e')
# Four-state potential cycle: all labels are qualitative; common endpoints.
# Preference icons are drawn with nuclear site centers from the native guest models.
co='#b53e34'; nn='#315b92'; att='#a56526'; elec='#694f8e'; ink='#20313b'
def mol(x,y,g):
    entries=[a for a in models[g]['pseudoAtoms'] if a[0]!='N_com']; zz=[a[1][2] for a in entries]; conv=5.2
    for p,q in zip(sorted(zz)[:-1],sorted(zz)[1:]):line(x+p*conv,y,x+q*conv,y,'#56626a',1.55)
    for name,pos in entries:
        color=co if name.startswith('O') else nn if name.startswith('N') else '#454c50'; rad=3.1 if name.startswith(('O','N')) else 2.75
        circle(x+pos[2]*conv,y,rad,color,'white',.25)
        circle(x+pos[2]*conv-.7,y-.9,.75,blend(color,.46))
# label at top of each node; molecules encode gas, name under each for accessibility
nodes=[(111,31,'WCA','N2'),(202,31,'Neutral LJ','CO2'),(111,93,'Charged WCA','CO2'),(202,93,'Charged LJ','CO2')]
for x0,y0,name,g in nodes:
    text(x0,y0-11,name,7.8,ink,'600')
    mol(x0,y0,g)
    text(x0,y0+13,('CO₂' if g=='CO2' else 'N₂'),7.5,co if g=='CO2' else nn,'600')
for y0 in [31,93]:
    arrow(125,y0,188,y0,att);text(156.5,y0-4.6,'+ attraction',7.7,att,'500')
for x0 in [111,202]:
    arrow(x0,48,x0,72,elec)
# label each electrostatic arrow in the otherwise open cycle interior
text(116.5,64.5,'+ charge',7.6,elec,anchor='start')
text(196.5,64.5,'+ charge',7.6,elec,anchor='end')
# Minimal qualifier: identifies what the molecular icons mean, without adding numerical claims.
text(157,119,'Preferred gas (Henry limit)',7.8,ink,'500')
svg.append('</svg>')
(O/'TOC_interaction_stages.svg').write_text('\n'.join(svg))
cairosvg.svg2pdf(url=str(O/'TOC_interaction_stages.svg'),write_to=str(O/'TOC_interaction_stages.pdf'))
cairosvg.svg2png(url=str(O/'TOC_interaction_stages.svg'),write_to=str(O/'TOC_interaction_stages.png'),output_width=1950,output_height=1050)
im=Image.open(O/'TOC_interaction_stages.png').convert('RGB')
im.resize((975,525),Image.Resampling.LANCZOS).save(O/'TOC_interaction_stages.tif',compression='tiff_lzw',dpi=(300,300))
im.save(O/'TOC_interaction_stages.png',dpi=(600,600))
meta={'framework_alias':'M085','framework_identifier':s.name,'cif_sha256':hashlib.sha256((P/'M085.cif').read_bytes()).hexdigest(),'cif_sites':len(s.sites),'rendered_heavy_atom_replicas':len(connected),'rendered_distance_connections':n_bonds,'state_log_selectivity':{k:float(r[k]) for k in ['L00','L10','L01','L11']},'joint16_bounds':{k:float(r[k]) for k in ['L00_family16_lo','L00_family16_hi','L01_family16_lo','L01_family16_hi']},'dimensions_in':[3.25,1.75],'png_dpi':600,'rendering_note':'Actual fractional coordinates, periodic replicas, orthographic projection. H and isolated crop-boundary atoms omitted. Inferred distance connections for display only. Gas icons indicate the sign of selectivity, not adsorption poses, loading, molecular trajectories, or binding-site assignments. Guest-site distances from representative native input definitions; no energy computations. Two routes are potential switches, not time evolution.'}
(O/'toc_provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
print(meta)
