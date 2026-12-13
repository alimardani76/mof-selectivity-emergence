"""Deterministic CIF-derived VTK ball-and-stick rendering, no generative imagery.
Requires numpy, scipy, gemmi, vtk, matplotlib, pillow. Offscreen EGL or OSMesa.
"""
from pathlib import Path
import hashlib,itertools,json
import numpy as np
import gemmi,vtk
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from vtk.util.numpy_support import numpy_to_vtk
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
P=Path(__file__).resolve().parent
META={'M029':('DB0-m15_o100_o150_f0_fsc_repeat.cif','783d37c49164f607f5e2ecd12bd69bca63ed71e4ce95072b9db2dbb56e176cd6',0.1406952326393931),'M085':('DB0-m15_o11_o30_jea_repeat.cif','43928a696963cd61920f5bdfed46f9661e89bce843890a01a556fee91aaa75ea',2.0006886354361075)}
TAGS=['_atom_site_type_symbol','_atom_site_label','_atom_site_fract_x','_atom_site_fract_y','_atom_site_fract_z','_atom_type_partial_charge']
# Standard element distinction, muted carbon, saturated metal/heteroatoms.
COL={'Co': (0.08627450980392157, 0.5490196078431373, 0.5686274509803921), 'O': (0.9411764705882353, 0.0, 0.0), 'N': (0.18823529411764706, 0.3137254901960784, 0.9725490196078431), 'C': (0.3215686274509804, 0.3411764705882353, 0.3607843137254902), 'H': (1.0, 1.0, 1.0)}
RAD={'Co':.43,'O':.29,'N':.30,'C':.23,'H':.13}; RC={'Co':1.26,'O':.66,'N':.71,'C':.76,'H':.31}
SH=np.array(list(itertools.product(range(-2,3),repeat=3)))
def load(alias):
 name,sha,E=META[alias]; f=P/name; assert hashlib.sha256(f.read_bytes()).hexdigest()==sha
 b=gemmi.cif.read_file(str(f)).sole_block(); rows=[list(r) for r in b.find(TAGS)]
 e=np.array([r[0] for r in rows]); labels=np.array([r[1] for r in rows]); frac=np.array([r[2:5] for r in rows],float); q=np.array([r[5] for r in rows],float)
 c=gemmi.UnitCell(*[float(b.find_value('_cell_'+k)) for k in ['length_a','length_b','length_c','angle_alpha','angle_beta','angle_gamma']]); mat=np.array(c.orth.mat.tolist()).T
 return e,labels,frac,q,mat,E

def points(x):
 p=vtk.vtkPoints();p.SetData(numpy_to_vtk(np.asarray(x,dtype=np.float64),deep=True));return p

def property_(actor,col):
 p=actor.GetProperty();p.SetColor(*col);p.SetAmbient(.24);p.SetDiffuse(.76);p.SetSpecular(.36);p.SetSpecularPower(34);p.SetInterpolationToPhong()

def spheres(r,x,rad,col):
 if len(x)==0:return
 d=vtk.vtkPolyData();d.SetPoints(points(x));s=vtk.vtkSphereSource();s.SetRadius(rad);s.SetThetaResolution(32);s.SetPhiResolution(24)
 m=vtk.vtkGlyph3DMapper();m.SetInputData(d);m.SetSourceConnection(s.GetOutputPort());m.ScalingOff();m.ScalarVisibilityOff();a=vtk.vtkActor();a.SetMapper(m);property_(a,col);r.AddActor(a)

def rods(r,segments,rad,col):
 if not len(segments):return
 p=vtk.vtkPolyData();p.SetPoints(points(np.array(segments).reshape(-1,3)));lines=vtk.vtkCellArray()
 for i in range(len(segments)):lines.InsertNextCell(2);lines.InsertCellPoint(2*i);lines.InsertCellPoint(2*i+1)
 p.SetLines(lines);t=vtk.vtkTubeFilter();t.SetInputData(p);t.SetRadius(rad);t.SetNumberOfSides(16);t.CappingOn();m=vtk.vtkPolyDataMapper();m.SetInputConnection(t.GetOutputPort());a=vtk.vtkActor();a.SetMapper(m);property_(a,col);r.AddActor(a)

def infer_bonds(x,e):
 out=[]
 for i,j in sorted(cKDTree(x).query_pairs(2.5)):
  a,b=e[i],e[j];d=np.linalg.norm(x[i]-x[j]);
  if 'Co' in (a,b): yes=(a in ('O','N') or b in ('O','N')) and .8<d<=2.5
  else:yes=not(a==b=='H') and .65<d<=1.17*(RC[a]+RC[b])
  if yes:out.append((i,j))
 return out

def unit_vector(x):return np.array(x)/np.linalg.norm(x)
def view_basis(n,up):
 n=unit_vector(n);u=unit_vector(np.cross(up,n));v=np.cross(n,u);return np.stack([u,v,n],axis=1)

def render(name,x,e,bonds,n,up,center,scale,size,rad_mult=1.,bond_radius=.085,cell=None):
 r=vtk.vtkRenderer();r.SetBackground(1,1,1);r.AutomaticLightCreationOff()
 # Consistent three-light camera setup; no depth hallucination or geometry reconstruction.
 for pos,intensity in [((-3,4,5),.78),((4,1,3),.40),((0,-3,2),.24)]:
  l=vtk.vtkLight();l.SetLightTypeToCameraLight();l.SetPosition(*pos);l.SetFocalPoint(0,0,0);l.SetIntensity(intensity);r.AddLight(l)
 for el in COL:
  spheres(r,x[e==el],RAD[el]*rad_mult,COL[el]);segs=[]
  for i,j in bonds:
   mid=(x[i]+x[j])/2
   if e[i]==el:segs.append((x[i],mid))
   if e[j]==el:segs.append((x[j],mid))
  rods(r,segs,bond_radius,tuple(.78*z+.22*.50 for z in COL[el]))
 if cell is not None:
  verts=np.array(list(itertools.product([0,1],repeat=3)))@cell
  bits=np.array(list(itertools.product([0,1],repeat=3)));edges=[(verts[i],verts[j]) for i,j in itertools.combinations(range(8),2) if np.abs(bits[i]-bits[j]).sum()==1]
  rods(r,edges,.025,(.69,.73,.77))
 cam=r.GetActiveCamera();n=unit_vector(n);cam.SetFocalPoint(*center);cam.SetPosition(*(center+n*100));cam.SetViewUp(*up);cam.ParallelProjectionOn();cam.SetParallelScale(scale);r.ResetCameraClippingRange()
 w=vtk.vtkRenderWindow();w.SetOffScreenRendering(1);w.SetSize(*size);w.SetMultiSamples(8);w.AddRenderer(r);w.Render()
 f=vtk.vtkWindowToImageFilter();f.SetInput(w);f.ReadFrontBufferOff();f.Update();wr=vtk.vtkPNGWriter();wr.SetFileName(str(P/(name+'.png')));wr.SetInputConnection(f.GetOutputPort());wr.Write();w.Finalize()
 print(name,'atoms',len(x),'contacts',len(bonds),flush=True)

results={}; scenes={}
for alias in META:
 e,l,fr,q,mat,E=load(alias);i=np.where(l=='Co1')[0][0]
 # Display-only periodic origin shift, not a displacement or relaxation.
 rep=np.array([2,2,2]);shift=fr[i]-.5;f=(fr-shift)%1
 offsets=np.array(list(itertools.product(*[range(n) for n in rep])))
 x=np.concatenate([(f+o)@mat for o in offsets]);el=np.tile(e,len(offsets));keep=el!='H';x=x[keep];el=el[keep];bonds=infer_bonds(x,el)
 # View approximately along crystallographic c, slightly tilted to show depth.
 n=unit_vector(mat[2])+.52*unit_vector(mat[0])-.36*unit_vector(mat[1]);up=unit_vector(mat[1]);basis=view_basis(n,up);center=(rep/2)@mat
 proj=(x-center)@basis; ext=np.max(np.abs(proj[:,:2]),axis=0);scenes[alias]=(x,el,bonds,n,up,center,ext,rep[:,None]*mat)
 # Exact periodic nearest donor positions for representative Co1, including image offsets.
 loc=[]
 for j in np.where(np.isin(e,['O','N']))[0]:
  vec=(fr[j]-fr[i]+SH)@mat;ds=np.linalg.norm(vec,axis=1);k=np.argmin(ds)
  if ds[k]<=2.5:loc.append((j,vec[k],float(ds[k])))
 vec=np.array([[0,0,0]]+[v for j,v,d in loc]);le=np.array(['Co']+[e[j] for j,v,d in loc]);
 best=None
 for th in np.linspace(0,2*np.pi,72,endpoint=False):
  for zz in [-.9,-.6,-.3,0,.3,.6,.9]:
   nn=np.array([np.cos(th),np.sin(th),zz]);B=view_basis(nn,[0,0,1]);pr=(vec@B)[:,:2];dd=cdist(pr,pr);np.fill_diagonal(dd,np.inf);score=dd.min()
   if best is None or score>best[0]:best=(score,nn)
 render(alias+'_local',vec,le,[(0,k) for k in range(1,len(vec))],best[1],[0,0,1],np.zeros(3),2.85,(2100,1575),1.25,.13)
 results[alias]={'sha256':META[alias][1],'composition':{z:int(sum(e==z)) for z in set(e)},'mean_Co_charge':float(q[e=='Co'].mean()),'Co1_charge':float(q[i]),'rms_site_charge':float(np.sqrt(np.mean(q*q))),'E':E,'local_contacts':[{'element':e[j],'label':l[j],'distance_A':d,'vector_A':v.tolist()} for j,v,d in loc],'overview_replication':rep.tolist(),'overview_origin_shift_fractional':shift.tolist(),'overview_H_hidden':True,'overview_camera_direction':n.tolist(),'local_camera_direction':best[1].tolist()}
 # data retained for plots
 results[alias]['charges_by_element']={z:q[e==z].tolist() for z in COL if np.any(e==z)}
scale=max(max(s[6][1],s[6][0]) for s in scenes.values())*1.04
for alias,(x,e,bonds,n,up,center,ext,cell) in scenes.items():render(alias+'_framework',x,e,bonds,n,up,center,scale,(2100,2100),1.32,.115,cell=None)
# Publication layout. The 3D images are high-resolution renders; labels remain vector in PDF.
font='Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'Arimo';plt.rcParams.update({'font.family':font,'font.size':9,'pdf.fonttype':42,'axes.linewidth':.7})
fig=plt.figure(figsize=(7.2,6.1),facecolor='white')
# physical aspect of image maintained; explicit shared scales
for col,alias in enumerate(META):
 left=.035+col*.49; xmid=left+.22; z=results[alias];
 ax=fig.add_axes([left,.43,.46,.49]);ax.imshow(Image.open(P/(alias+'_framework.png')));ax.axis('off');
 fig.text(left,.953,'AB'[col],fontsize=14,fontweight='bold');fig.text(left+.052,.953,alias,fontsize=12,fontweight='bold');
 ax.plot([.06,.06+5/(2*scale)],[.035,.035],color='#282b30',lw=1.6,transform=ax.transAxes);ax.text(.06,.055,'5 Å',transform=ax.transAxes,fontsize=8)
 ax2=fig.add_axes([left+.005,.105,.28,.30]);ax2.imshow(Image.open(P/(alias+'_local.png')));ax2.axis('off');fig.text(left,.404,'CD'[col],fontsize=14,fontweight='bold');fig.text(left+.052,.404,'Co1 local environment',fontsize=10,fontweight='bold');
 ax2.plot([.08,.08+1/(2*2.85*1400/1050)],[.035,.035],color='#282b30',lw=1.6,transform=ax2.transAxes);ax2.text(.08,.06,'1 Å',transform=ax2.transAxes,fontsize=8)
 fig.text(left+.29,.305,'4 O + 1 N' if alias=='M029' else '4 O',fontweight='bold',fontsize=11)
 fig.text(left+.29,.273,'Donors within 2.50 Å',fontsize=8.1)
 fig.text(left+.29,.218,'Mean Co charge',fontsize=8.3,color='#525b65');fig.text(left+.29,.184,f'+{z["mean_Co_charge"]:.3f} e',fontsize=12,fontweight='bold',color='#285b90')
 fig.text(left+.29,.146,'RMS site charge',fontsize=8.3,color='#525b65');fig.text(left+.29,.112,f'{z["rms_site_charge"]:.3f} e',fontsize=12,fontweight='bold')
fig.add_artist(Line2D([.5,.5],[.105,.96],transform=fig.transFigure,color='#d9dde1',lw=.65))
fig.legend(handles=[Line2D([0],[0],marker='o',ls='',label=k,markerfacecolor=v,markeredgecolor='none',markersize=7) for k,v in COL.items() if k!='H'],loc='lower center',bbox_to_anchor=(.5,.055),ncol=4,frameon=False,handletextpad=.2,columnspacing=1.5)
fig.text(.5,.034,'2 × 2 × 2 display cells; H omitted for clarity. Contacts inferred from distances.',ha='center',fontsize=7.6)
fig.text(.5,.014,'Both local views use exact periodic images from the authenticated CIFs.',ha='center',fontsize=7.6)
for ext in ['png','pdf']:fig.savefig(P/f'M029_M085_VTK_structure_panel.{ext}',dpi=600,facecolor='white')
plt.close(fig)
(P/'render_provenance.json').write_text(json.dumps({'element_palette':COL,'software':f'VTK {vtk.vtkVersion.GetVTKVersion()}','font':font,'overview_parallel_scale_A':scale,'local_parallel_scale_A':2.85,'structures':results,'limits':'Distance-inferred contacts; no bond order, formal oxidation state, adsorption pose, or connected pore pathway inferred.'},indent=2))
