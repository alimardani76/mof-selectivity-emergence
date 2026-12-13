"""Reaggregate charge sensitivity, independent native contrasts, accessibility and chemical counts.
Run from the repository root. No simulations, model fitting or raw trajectory access required.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t


def reproduce(root, out):
    out.mkdir(parents=True, exist_ok=True)
    charge = root / "data/charge_sensitivity"
    seeds = pd.read_csv(charge / "seed_effects.csv")
    published = pd.read_csv(charge / "effects_summary.csv")
    rows = []
    for (alias, effect, observable), g in seeds.groupby(["alias", "effect", "observable"]):
        n = len(g); assert n == 3
        mean = g.value.mean()
        between = g.value.std(ddof=1) / np.sqrt(n)
        raw = np.linalg.norm(g.SE_raw) / n
        block = np.linalg.norm(g.SE_10k_block) / n
        se = max(between, raw, block)
        family = 15 if effect.startswith("delta_") else 8
        w = t.ppf(1 - .05/(2*family), n-1)*se
        rows.append(dict(alias=alias, effect=effect, observable=observable, mean=mean, SE=se,
                         family_size=family, family_lower=mean-w, family_upper=mean+w))
    effects = pd.DataFrame(rows)
    check = effects.merge(published, on=["alias", "effect", "observable"], suffixes=("_new", "_archive"), validate="one_to_one")
    assert len(check) == len(published) == len(effects)
    for k in ("mean", "SE", "family_lower", "family_upper"):
        np.testing.assert_allclose(check[k+"_new"], check[k+"_archive"], rtol=1e-10, atol=1e-12)
    effects.to_csv(out/"charge_effects.csv", index=False)
    print("Charge-model contrasts reproduced:", len(effects))

    native = pd.read_csv(root/"data/m085_sampling/gas_by_seed.csv")
    actual = pd.read_csv(root/"data/m085_sampling/M085_M029_contrast.csv")
    def log_k(alias, mode, gas, cohort):
        g = native[(native.alias==alias)&(native['mode']==mode)&(native.gas==gas)&(native.cohort==cohort)]
        assert len(g) in (3,6)
        return g.ln_kh.mean()
    r=[]
    for cohort in actual.cohort:
        g={}
        for gas in ('CO2','N2'):
            g[gas]=(log_k('M085','full',gas,cohort)-log_k('M085','lj_only',gas,'original10k_n3')
                   -log_k('M029','full',gas,'original50k_n3')+log_k('M029','lj_only',gas,'original10k_n3'))
        delta=g['CO2']-g['N2']
        r.append(dict(cohort=cohort,CO2_response_contrast=g['CO2'],N2_response_contrast=g['N2'],E_difference=delta,ratio_of_charging_enhancement_factors=np.exp(delta)))
    r=pd.DataFrame(r)
    for k in r.columns[1:]: np.testing.assert_allclose(r[k],actual[k],rtol=1e-10,atol=1e-12)
    r.to_csv(out/'native_contrasts.csv',index=False)

    access = root/'data/molecular_accessibility'
    raw=pd.concat([pd.read_csv(p) for p in sorted(access.glob('*_weights.csv'))],ignore_index=True)
    groups=['alias','grid_factor','sigma_scale','n']; cats=['proxy_rejected','isolated_graph','percolating','admissible_unattached']; rows=[]
    for key,g in raw.groupby(groups):
        assert len(g)==3
        row=dict(zip(groups,key));row['n_poses_per_seed']=row.pop('n')
        for cat in cats:
            row[cat+'_pooled_fraction']=np.average(g[cat+'_fraction'],weights=g.unmasked_B)
            row[cat+'_mean_seed_fraction']=g[cat+'_fraction'].mean()
        assert abs(sum(row[c+'_pooled_fraction'] for c in cats)-1)<1e-12
        rows.append(row)
    a=pd.DataFrame(rows); ref=pd.read_csv(access/'classified_weights_summary.csv'); keys=['alias','grid_factor','sigma_scale','n_poses_per_seed']
    check=a.merge(ref,on=keys,suffixes=('_new','_archive'),validate='one_to_one');assert len(check)==len(ref)==len(a)
    for c in cats:
        for k in ('_pooled_fraction','_mean_seed_fraction'):
            np.testing.assert_allclose(check[c+k+'_new'],check[c+k+'_archive'],rtol=1e-10,atol=1e-12)
    a.to_csv(out/'accessibility_fractions.csv',index=False)

    d=pd.read_csv(root/'data/structural/chemistry/framework_assignments.csv');assert len(d)==238
    rows=[]
    for scope,x in [('all',d),('cluster_3705',d[d.source_metal_cluster==3705])]:
        for group,g in x.groupby('group',sort=False):
            present=int((g.vacant_axial_probe_connected_sites_fine>0).sum()); n=len(g)
            rows.append(dict(scope=scope,group=group,n=n,present=present,present_fraction=present/n))
    a=pd.DataFrame(rows); ref=pd.read_csv(root/'data/structural/chemistry/conditional_axial_counts.csv')
    pd.testing.assert_frame_equal(a.sort_values(['scope','group']).reset_index(drop=True),ref.sort_values(['scope','group']).reset_index(drop=True),check_exact=False)
    a.to_csv(out/'conditional_axial_counts.csv',index=False)
    print('Native contrasts, accessibility fractions and conditional chemistry reproduced.')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--out',type=Path,default=Path('generated/interaction_response'));a=ap.parse_args();reproduce(a.root,a.out)
