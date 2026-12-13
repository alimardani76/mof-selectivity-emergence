"""Exact preserved WCA pairs with explicit periodic image summation.

No physical parameter substitution. Independent implementation must pass the
native LAMMPS fixed-pose gate before it may generate correction-pilot values.
"""
from pathlib import Path
import sys,re,json,hashlib,itertools
import numpy as np
from scipy.spatial import cKDTree
from numba import njit
BASE=Path(__file__).resolve().parent; ROOT=BASE; T=298.; R_ENGINE=.0019872067; R_ANALYSIS=.00198720425864083
class Resolver:
 def project(self,p):
  return BASE/'decks'/Path(p).parent.name/Path(p).name
def decode(p): return Path(p).read_text()
R=Resolver()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def quat_directions(u):
 """Shoemake uniform quaternion; return rotation of original +z axis."""
 qx=np.sqrt(1-u[:,0])*np.sin(2*np.pi*u[:,1]);qy=np.sqrt(1-u[:,0])*np.cos(2*np.pi*u[:,1]);qz=np.sqrt(u[:,0])*np.sin(2*np.pi*u[:,2]);qw=np.sqrt(u[:,0])*np.cos(2*np.pi*u[:,2])
 return np.column_stack((2*(qx*qz+qw*qy),2*(qy*qz-qw*qx),1-2*(qx*qx+qy*qy)))
def legacy_directions(rng,n):
 axes=np.empty((n,3));filled=0
 while filled<n:
  a=rng.uniform(-1,1,(n-filled+32,3));a=a[(a*a).sum(axis=1)<=1];k=min(len(a),n-filled);axes[filled:filled+k]=a[:k];filled+=k
 axes/=np.linalg.norm(axes,axis=1)[:,None];angle=rng.uniform(0,2*np.pi,n);c=np.cos(angle);s=np.sin(angle);z=axes[:,2]
 return np.column_stack((axes[:,1]*s+axes[:,0]*z*(1-c),-axes[:,0]*s+axes[:,1]*z*(1-c),c+z*z*(1-c)))
@njit(nogil=True,cache=False)
def kernel(points,site_types,images,image_types,flat,offset,eps,sigma,rc):
 out=np.zeros(len(points));counts=np.zeros(len(points),np.int64)
 for i in range(len(points)):
  it=site_types[i]
  for k in range(offset[i],offset[i+1]):
   j=flat[k];jt=image_types[j];dx=points[i,0]-images[j,0];dy=points[i,1]-images[j,1];dz=points[i,2]-images[j,2];r2=dx*dx+dy*dy+dz*dz;cut=rc[it,jt]
   if r2<cut*cut:
    if r2==0:out[i]=np.inf;continue
    s2=sigma[it,jt]*sigma[it,jt]/r2;s6=s2*s2*s2;cs6=(sigma[it,jt]/cut)**6
    out[i]+=4*eps[it,jt]*(s6*s6-s6-cs6*cs6+cs6);counts[i]+=1
 return out,counts
class Model:
 def __init__(self,alias,gas):
  self.alias=alias;self.gas=gas;prefix=f'distribution/ARCMOF_WCA_LAMMPS_V1/jobs/{alias}/'
  self.sources={n:R.project(prefix+n) for n in [f'in.{gas}.s58101.wca',gas+'.data',gas+'.mol']}
  self.deck=decode(self.sources[f'in.{gas}.s58101.wca']);data=decode(self.sources[gas+'.data']);mol=decode(self.sources[gas+'.mol'])
  lengths=[]
  for axis in ['x','y','z']:
   z=re.search(rf'^\s*([\d.eE+-]+)\s+([\d.eE+-]+)\s+{axis}lo\s+{axis}hi',data,re.M);assert float(z[1])==0;lengths.append(float(z[2]))
  tilt=re.search(r'^\s*([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+xy xz yz',data,re.M);xy,xz,yz=map(float,tilt.groups());lx,ly,lz=lengths
  self.H=np.array([[lx,0,0],[xy,ly,0],[xz,yz,lz]]);self.inverse=np.linalg.inv(self.H)
  self.natoms=int(re.search(r'^(\d+) atoms',data,re.M)[1]);self.ntypes=int(re.search(r'^(\d+) atom types',data,re.M)[1])
  lines=data.split('Atoms # full',1)[1].strip().splitlines();atoms=np.array([list(map(float,l.split())) for l in lines if l.strip()]);assert len(atoms)==self.natoms and (atoms[:,3]==0).all()
  self.types=atoms[:,2].astype(np.int64);self.positions=(atoms[:,4:7]@self.inverse%1)@self.H
  shifts=np.array(list(itertools.product([-1,0,1],repeat=3)))@self.H;self.images=(self.positions[None,:,:]+shifts[:,None,:]).reshape(-1,3);self.image_types=np.tile(self.types,27);self.tree=cKDTree(self.images)
  shape=(self.ntypes+1,self.ntypes+1);self.eps=np.zeros(shape);self.sigma=np.zeros(shape);self.rc=np.zeros(shape)
  for z in re.findall(r'^pair_coeff (\d+) (\d+) ([\d.eE+-]+) ([\d.eE+-]+) ([\d.eE+-]+)',self.deck,re.M):
   i,j=int(z[0]),int(z[1]);e,s,c=map(float,z[2:]);self.eps[i,j]=self.eps[j,i]=e;self.sigma[i,j]=self.sigma[j,i]=s;self.rc[i,j]=self.rc[j,i]=c
  coords=mol.split('Coords',1)[1].split('Types',1)[0];types=mol.split('Types',1)[1].split('Charges',1)[0]
  self.site_coords=np.array([list(map(float,l.split()[1:])) for l in coords.splitlines() if l.strip()]);self.site_types=np.array([int(l.split()[1]) for l in types.splitlines() if l.strip()],np.int64)
  assert np.all(self.site_coords[:,:2]==0),'Linear guests only; stop instead of substituting rotation'
  self.site_z=self.site_coords[:,2];self.maxcut=float(self.rc.max());self.source_hashes={n:dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for n,p in self.sources.items()}
 def energies(self,centers,directions):
  centers=(centers@self.inverse%1)@self.H
  points=(centers[:,None,:]+directions[:,None,:]*self.site_z[None,:,None]).reshape(-1,3);types=np.tile(self.site_types,len(centers));neighbors=self.tree.query_ball_point(points,self.maxcut,workers=1,return_sorted=False)
  sizes=np.fromiter((len(x) for x in neighbors),dtype=np.int64,count=len(neighbors));offset=np.r_[0,np.cumsum(sizes)];flat=np.concatenate(neighbors).astype(np.int64) if offset[-1] else np.empty(0,np.int64)
  energy,counts=kernel(points,types,self.images,self.image_types,flat,offset,self.eps,self.sigma,self.rc)
  return energy.reshape(len(centers),-1).sum(axis=1)
