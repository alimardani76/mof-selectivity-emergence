"""Reproduce spherical-probe, coordination and prediction-residual diagnostics.
Usage: python analysis/spherical_probe.py /path/to/mof-selectivity-emergence [--out results]
Dependencies: numpy, pandas. No simulation, fit, or input file modification.
Input commit: 736ac5d78ab4ddfafcaaa77f377cdcc1fce03d0c.
"""
from pathlib import Path
from itertools import product
import argparse, json
import numpy as np
import pandas as pd

FIELDS = {
    'M029': ('DB0-m15_o100_o150_f0_fsc_repeat','M029_CO2_full_0.75A_adaptive'),
    'M085': ('DB0-m15_o11_o30_jea_repeat','M085_CO2_full_0.75A_32768orient'),
}

def geometry(repo, alias, factor):
    name, field = FIELDS[alias]
    folder = repo/'simulation/raspa/templates'/alias/'full'
    ff = json.loads((folder/'force_field.json').read_text())
    sigma = {x['name']: x['parameters'][1] for x in ff['SelfInteractions'] if len(x.get('parameters',[])) >= 2}
    atoms=[]
    for line in (folder/(name+'.cif')).read_text().splitlines():
        x=line.split()
        if len(x)==6 and sigma.get(x[1],0)>0:
            atoms.append((np.array(x[2:5],float),sigma[x[1]]/2+1.65))
    assert len(atoms)=={'M029':68,'M085':54}[alias]
    with np.load(repo/'simulation/spatial'/field/'field.npz') as data:
        coords=data['fractional_coordinates'].reshape(-1,3)
        H=data['unit_cell_vectors_A'].reshape(3,3)
        coarse=tuple(int(x) for x in data['shape'].ravel())
        logw=data['log_weight'].ravel()
    n=np.array(coarse)*factor; shape=tuple(n); origin=coords[0]
    nodes=np.indices(shape).reshape(3,-1).T/n + origin
    mask=np.ones(len(nodes),bool)
    images=np.array(list(product([-1,0,1],repeat=3)))
    for f,r in atoms:
        active=np.flatnonzero(mask)
        d=nodes[active]-f; d-=np.rint(d)
        hit=np.zeros(len(active),bool)
        for image in images:
            cart=(d+image)@H
            hit |= np.einsum('ij,ij->i',cart,cart)<r*r
        mask[active[hit]]=False
    # Winding via integer lattice-image potentials assigned during BFS.
    mask=mask.reshape(shape); labels=np.full(shape,-1,int)
    offsets=np.zeros((*shape,3),int); components=[]
    for p0 in zip(*np.where(mask)):
        if labels[p0]>=0: continue
        j=len(components); labels[p0]=j; queue=[p0]; winding=np.zeros(3,bool)
        for p in queue:
            for axis,step in product(range(3),[-1,1]):
                q=list(p);q[axis]+=step;wrap=q[axis]//n[axis];q[axis]%=n[axis];q=tuple(q)
                if not mask[q]: continue
                offset=offsets[p].copy();offset[axis]+=wrap
                if labels[q]<0:
                    labels[q]=j; offsets[q]=offset;queue.append(q)
                else:
                    assert labels[q]==j
                    winding |= offsets[q]!=offset
        components.append((len(queue),winding))
    ix=np.rint((coords-origin)*n).astype(int)%n
    lab=labels[tuple(ix.T)];wind=np.array([w.any() for _,w in components],bool)
    blocked=lab<0; isolated=~blocked; isolated[~blocked]=~wind[lab[~blocked]]
    connected=~(blocked|isolated)
    m=np.max(logw[np.isfinite(logw)]); w=np.exp(logw-m); total=w.sum()
    fb,fi,fc=[float(w[x].sum()/total) for x in (blocked,isolated,connected)]
    return dict(alias=alias,factor=factor,nx=n[0],ny=n[1],nz=n[2],admissible_nodes=int(mask.sum()),
        components=len(components),winding_components=int(wind.sum()),isolated_components=int((~wind).sum()),
        winding_directions=''.join('abc'[k] for k in range(3) if any(v[k] for _,v in components)),
        weight_blocked=fb,weight_isolated=fi,weight_winding=fc,delta_ln_B_exclude_isolated=np.log1p(-fi),
        delta_ln_B_keep_winding=np.log(fc),unmasked_mean_weight=np.exp(m)*total/len(w))

def chemistry(repo):
    a=pd.read_csv(repo/'data/structural/population_structural.csv').sort_values('E',ascending=False)
    assert len(a)==238 and a.alias.is_unique
    groups=[]
    for name,b in [('upper24',a.iloc[:24]),('other214',a.iloc[24:])]:
        d=b.donor_signatures.astype(str)
        groups.append(dict(group=name,n=len(b),verified_CIFs=int(b.cif_sha256_verified.sum()),
            DB0=int(b.mof_id.str.startswith('DB0-').sum()),metal_cluster_coverage=int(b['mc-clusters:cluster_id'].notna().sum()),
            linker_cluster_coverage=int(b['flig-clusters:cluster_id'].notna().sum()),
            four_O_zero_N=int(d.str.startswith('4O+0N:').sum()),four_O_one_N=int(d.str.startswith('4O+1N:').sum()),
            zero_O_four_N=int(d.str.startswith('0O+4N:').sum()),cluster_3705=int((b['mc-clusters:cluster_id']==3705).sum()),
            verified_functional_group_annotations=0,verified_exposed_metal_site_annotations=0))
    return groups

def residuals(repo):
    a=pd.read_csv(repo/'ml/03_ML_OOF.csv'); rows=[]
    ts=['lnS_wca','delta_lnS_attr','delta_lnS_elec','lnS_full']
    for panel,b in a.groupby('panel'):
        r=b.pivot(index='mof_id',columns='target',values='residual')[ts]
        f=b.pivot(index='mof_id',columns='target',values='fold')[ts]
        y=b.pivot(index='mof_id',columns='target',values='observed')[ts]
        assert len(r)==238 and f.nunique(axis=1).eq(1).all()
        mae=r.abs().mean()
        rows.append(dict(panel=panel,n=len(r),matched_folds=238,
            max_observed_identity_residual=(y.iloc[:,:3].sum(axis=1)-y.iloc[:,3]).abs().max(),
            mae_WCA=mae.iloc[0],mae_A=mae.iloc[1],mae_E=mae.iloc[2],mae_full_direct=mae.iloc[3],
            mae_component_sum=r.iloc[:,:3].sum(axis=1).abs().mean(),sum_component_maes=mae.iloc[:3].sum(),
            pearson_A_E=r.iloc[:,1].corr(r.iloc[:,2]),opposite_A_E=int((r.iloc[:,1]*r.iloc[:,2]<0).sum())))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('repo',type=Path);p.add_argument('--out',type=Path,default=Path('generated/spherical_probe'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([geometry(a.repo,x,f) for x in FIELDS for f in (1,2)]).to_csv(a.out/'accessibility.csv',index=False)
    pd.DataFrame(chemistry(a.repo)).to_csv(a.out/'chemistry_coverage.csv',index=False)
    pd.DataFrame(residuals(a.repo)).to_csv(a.out/'ml_residuals.csv',index=False)
if __name__=='__main__':main()
