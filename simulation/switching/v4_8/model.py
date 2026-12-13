"""Neutral rigid insertion model reconstructed from archived force-field definitions.
No fitted coefficients, no generic substitute potential. Reduced energies U/kBT.
"""
import json,shlex,itertools,math
import numpy as np
from numba import njit
from prepare import DATA,SPEC
T=298.; CUT=12.; GRID=6.
GASES=('CO2','N2')
# Exact original host registry (K, Angstrom), guest model loaded from original archived RASPA JSON.
# Ni is the unchanged host parameter in the alternative-guest archive, not its guest parameters.
MASS={'H':1.00794,'C':12.0107,'N':14.0067,'O':15.9994,'Co':58.933194,'Ni':58.6934}

def read_cif(path):
    lines=path.read_text().splitlines(); scalars={}; rows=[];i=0
    while i<len(lines):
        s=lines[i].strip();i+=1
        if s=='loop_':
            heads=[]
            while i<len(lines) and lines[i].strip().startswith('_'):
                heads.append(lines[i].strip());i+=1
            while i<len(lines):
                s=lines[i].strip()
                if s.startswith(('_','loop_','data_')):break
                i+=1
                if not s or s.startswith('#'):continue
                a=shlex.split(s)
                if len(a)!=len(heads):raise ValueError('Unsupported CIF row')
                r=dict(zip(heads,a))
                if '_atom_site_fract_x' in r:rows.append(r)
                elif '_symmetry_equiv_pos_as_xyz' in r and r['_symmetry_equiv_pos_as_xyz'].replace(' ','')!='x,y,z':raise ValueError('Non-P1 symmetry')
        elif s.startswith('_'):
            k,v=shlex.split(s);scalars[k]=v
    if scalars['_symmetry_Int_Tables_number']!='1' or not rows:raise ValueError('Explicit P1 required')
    a,b,c=[float(scalars['_cell_length_'+k]) for k in 'abc']; al,be,ga=np.radians([float(scalars['_cell_angle_'+k]) for k in ('alpha','beta','gamma')]); x=np.cos(be); y=(np.cos(al)-x*np.cos(ga))/np.sin(ga)
    H=np.array([[a,0,0],[b*np.cos(ga),b*np.sin(ga),0],[c*x,c*y,c*np.sqrt(1-x*x-y*y)]])
    frac=np.array([[float(r['_atom_site_fract_'+k]) for k in 'xyz'] for r in rows])%1
    names=[r['_atom_site_label'] for r in rows];elements=[r['_atom_site_type_symbol'] for r in rows];charges=np.array([float(r['_atom_type_partial_charge']) for r in rows])
    if len(set(names))!=len(names) or any(float(r.get('_atom_site_occupancy',1))!=1 for r in rows):raise ValueError('Unique fully occupied atoms required')
    return H,frac,names,elements,charges

def heights(H):return abs(np.linalg.det(H))/np.linalg.norm(np.cross(H[[1,2,0]],H[[2,0,1]]),axis=1)
def cif_path(alias):return DATA/'structures/original_CIFs'/f'{SPEC["structures"][alias][0]}_repeat.cif'
def read_registry():
    raw=json.loads((DATA/'simulation/raspa/templates/M029/full/force_field.json').read_text())
    ni=json.loads((DATA/'simulation/sensitivity/models/M002/full/force_field.json').read_text())
    assert raw['MixingRule']=='Lorentz-Berthelot' and raw['TruncationMethod']=='shifted' and raw['CutOffVDW']==CUT and raw['TailCorrections'] is False
    host={};guest={}
    for d,only_ni in [(raw,False),(ni,True)]:
        lookup={v['name']:v for v in d['SelfInteractions']}
        for p in d['PseudoAtoms']:
            if only_ni and (not p['framework'] or p['element']!='Ni'):continue
            v=lookup[p['name']];pair=tuple(v['parameters']) if v['type'].lower()=='lennard-jones' else (0.,0.)
            key=p['element'] if p['framework'] else p['name'];target=host if p['framework'] else guest
            if key in target:assert target[key]==pair
            target[key]=pair
    return host,guest

def quat_directions(u):
    qx=np.sqrt(1-u[:,0])*np.sin(2*np.pi*u[:,1]);qy=np.sqrt(1-u[:,0])*np.cos(2*np.pi*u[:,1]);qz=np.sqrt(u[:,0])*np.sin(2*np.pi*u[:,2]);qw=np.sqrt(u[:,0])*np.cos(2*np.pi*u[:,2]);return np.column_stack((2*(qx*qz+qw*qy),2*(qy*qz-qw*qx),1-2*(qx*qx+qy*qy)))
def poses(rng,n,H):return rng.random((n,3))@H,quat_directions(rng.random((n,3)))

def cell_and_rep(alias):
    H,frac,names,elements,q=read_cif(cif_path(alias));rep=np.ceil(2*CUT/heights(H)).astype(int)
    if alias in ('M029','M085'):
        sim=json.loads((DATA/f'simulation/raspa/templates/{alias}/full/simulation_base.json').read_text())['Systems'][0]
        if not np.array_equal(rep,sim['NumberOfUnitCells']):raise ValueError(f'Cell replication mismatch {alias}: {rep} vs {sim["NumberOfUnitCells"]}')
    return H,frac,names,elements,q,rep

@njit(cache=True,nogil=True)
def pair_terms(r2,e,s2,shift):
    # WCA at the pair minimum; LJ shifted at 12 A. Direct complement avoids catastrophic subtraction near overlaps.
    if r2==0:return np.inf,-e-shift
    x=s2/r2; x3=x*x*x;lj=4*e*x3*(x3-1.)
    if r2<1.2599210498948732*s2:return max(0.,lj+e),-e-shift
    return 0.,lj-shift

@njit(cache=True,nogil=True)
def score(centers,axes,H,inv,z,eps,s2,shift,xyz,ht,origin,shape,starts):
    n=len(centers);out=np.empty((n,2));cut2=CUT*CUT
    for i in range(n):
        w=0.;d=0.
        for g in range(len(z)):
            point=centers[i]+axes[i]*z[g]
            # wrap every guest LJ site; explicit periodic images remove any skew-cell minimum-image ambiguity
            f0=point[0]*inv[0,0]+point[1]*inv[1,0]+point[2]*inv[2,0]
            f1=point[0]*inv[0,1]+point[1]*inv[1,1]+point[2]*inv[2,1]
            f2=point[0]*inv[0,2]+point[1]*inv[1,2]+point[2]*inv[2,2]
            f0-=math.floor(f0);f1-=math.floor(f1);f2-=math.floor(f2)
            x=f0*H[0,0]+f1*H[1,0]+f2*H[2,0];y=f0*H[0,1]+f1*H[1,1]+f2*H[2,1];zz=f0*H[0,2]+f1*H[1,2]+f2*H[2,2]
            for ix in range(max(0,int(math.floor((x-CUT-origin[0])/GRID))),min(shape[0]-1,int(math.floor((x+CUT-origin[0])/GRID)))+1):
                for iy in range(max(0,int(math.floor((y-CUT-origin[1])/GRID))),min(shape[1]-1,int(math.floor((y+CUT-origin[1])/GRID)))+1):
                    for iz in range(max(0,int(math.floor((zz-CUT-origin[2])/GRID))),min(shape[2]-1,int(math.floor((zz+CUT-origin[2])/GRID)))+1):
                        b=(ix*shape[1]+iy)*shape[2]+iz
                        for j in range(starts[b],starts[b+1]):
                            dx=x-xyz[j,0];dy=y-xyz[j,1];dz=zz-xyz[j,2];r2=dx*dx+dy*dy+dz*dz
                            if r2<cut2:
                                t=ht[j];v,c=pair_terms(r2,eps[g,t],s2[g,t],shift[g,t]);w+=v;d+=c
        out[i,0]=w;out[i,1]=d
    return out

class Model:
    def __init__(self,alias,gas):
        H,frac,names,elements,q,rep=cell_and_rep(alias);self.H=H*rep[:,None];self.inv=np.linalg.inv(self.H);self.rep=rep
        host,guest=read_registry();types=sorted(set(elements));ht=np.array([types.index(e) for e in elements],dtype=np.int64)
        offsets=np.array(list(itertools.product(*[range(int(r)) for r in rep])))
        positions=(((frac[None,:,:]+offsets[:,None,:])/rep)@self.H).reshape(-1,3);ht=np.tile(ht,len(offsets))
        corners=np.array(list(itertools.product([0,1],repeat=3)))@self.H;lo=corners.min(0)-CUT-1e-8;hi=corners.max(0)+CUT+1e-8
        # All translated images within the bounding box plus cutoff. Each width >= 2 cutoff.
        images=(positions[None,:,:]+(np.array(list(itertools.product([-1,0,1],repeat=3)))@self.H)[:,None,:]).reshape(-1,3);ht=np.tile(ht,27)
        mask=np.all((images>=lo)&(images<=hi),axis=1);images=images[mask];ht=ht[mask]
        shape=np.floor((hi-lo)/GRID).astype(np.int64)+1;bins=np.floor((images-lo)/GRID).astype(np.int64);flat=(bins[:,0]*shape[1]+bins[:,1])*shape[2]+bins[:,2];order=np.argsort(flat,kind='stable');counts=np.bincount(flat,minlength=int(np.prod(shape)));self.arr=(np.ascontiguousarray(images[order]),np.ascontiguousarray(ht[order]),lo,shape,np.r_[0,np.cumsum(counts)].astype(np.int64))
        g=json.loads((DATA/f'simulation/raspa/templates/shared/{gas}.json').read_text());sites=[(name,pos[2]) for name,pos in g['pseudoAtoms'] if guest[name][0]>0];self.z=np.array([s[1] for s in sites]);self.eps=np.array([[np.sqrt(guest[name][0]*host[e][0])/T for e in types] for name,_ in sites]);self.s2=np.array([[((guest[name][1]+host[e][1])/2)**2 for e in types] for name,_ in sites]);x3=(self.s2/CUT**2)**3;self.shift=4*self.eps*x3*(x3-1)
    def energy(self,centers,axes):return score(centers,axes,self.H,self.inv,self.z,self.eps,self.s2,self.shift,*self.arr)
