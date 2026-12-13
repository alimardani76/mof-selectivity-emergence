"""Usage: python checks.py PATH_TO_mof-selectivity-emergence OUTPUT_FOLDER
Requires Python 3, numpy, pandas and scipy. Reads existing results only.
"""
import sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
root, out = map(Path, sys.argv[1:3])
out.mkdir(exist_ok=True,parents=True)
inputs = []
def read(path):
    b = (root/path).read_bytes()
    inputs.append(dict(path=path, git_blob_sha1=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()))
    return pd.read_csv(root/path)
o=read('data/interaction/04_WEIGHT_OVERLAP.csv')
s=read('data/interaction/04_SEED_RESULTS.csv')
w=read('data/derived/switching.csv').set_index('alias')
g=read('data/derived/grid.csv')
pop=read('data/derived/population.csv').set_index('alias')
a=read('data/structural/population_structural.csv').set_index('alias')
c=read('ml/03_CHARGE_FEATURES.csv').set_index('alias')
assert len(a)==238 and set(a.index)==set(c.index)==set(pop.index)
assert np.allclose(pop.E,a.loc[pop.index,'E'])
assert set(g.alias)==set(w.index) and len(g)==72
assert (g[g.lambda_value==.05].family_hi<0).all()
assert (g[g.lambda_value==.10].point_hi<0).all() and (g[g.lambda_value==.20].point_lo>0).all()
print('Family-resolved at 0.10 and 0.20:',set(g.query("lambda_value==.10 & family_hi<0").alias)&set(g.query("lambda_value==.20 & family_lo>0").alias))
o=o[o.pair.isin(['00_to_01','10_to_11'])]
assert len(o)==96 and (o.n==1000000).all()
b=o.pivot(index=['alias','seed'],columns=['gas','pair'],values='BC')
b.columns=['_'.join(t) for t in b.columns]
assert b.shape==(24,4) and not b.isna().any().any()
b.index.names=['alias','seed_label']
s=s[s.origin!='REUSED_ORIGINAL_RASPA']
assert set(s[s.state_or_condition=='lambda_050'].CO2_n)=={200000}
for gas in ('CO2','N2'):
    x=s.pivot(index=['alias','seed_label'],columns='state_or_condition',values=gas+'_logB')
    assert set(x.index)==set(b.index)
    # Population identity. The 200k midpoint is a subset of the 1M corner sample.
    b[gas+'_log_BC_neutral_est']=x.lambda_050-.5*(x['00']+x['10'])
    ig=(x['11']-x['10']-x['01']+x['00']).groupby(level=0).mean()
    assert np.allclose(ig.loc[w.index],w[gas+'_I_common'])
    b[gas+'_BC_drop']=b[gas+'_00_to_01']-b[gas+'_10_to_11']
b['midpoint_log_selectivity_deviation']=b.CO2_log_BC_neutral_est-b.N2_log_BC_neutral_est
assert (b[['CO2_BC_drop','N2_BC_drop']]>0).all().all()
assert (b.midpoint_log_selectivity_deviation<0).all()
b.to_csv(out/'seed_diagnostics.csv')
m=b.groupby(level=0).mean()
for gas in ('CO2','N2'):
    m[gas+'_BC_neutral_est']=np.exp(m[gas+'_log_BC_neutral_est'])
m=m.join(w[['CO2_I_common','N2_I_common','I_common','I_reference','I_common_family8_lo','I_reference_family8_lo']])
m.to_csv(out/'framework_diagnostics.csv')
print('Eight framework medians and sensitivity excluding two full-state flags')
print(pd.concat([m.median(),m.drop(['M084','M085']).median()],axis=1))
z=a.join(c[['charge_min_e','charge_max_e']]).join(pop[['flag']])
f=z['all_topology_lists:Crystalnet']=='fsc'
rows=[]
for label,k in [('all',z),('unflagged',z[~z.flag]),('fsc',z[f]),('fsc_unflagged',z[f&~z.flag]),('Co',z[z.metal=='Co']),('Ni',z[z.metal=='Ni'])]:
    r=dict(group=label,n=len(k))
    for var in ['charge_min_e','charge_max_e','charge_rms_e_cif','metal_mean_charge_e','metal_density_nm3','geom_df']:
        r['rho_E_vs_'+var]=k.E.corr(k[var],method='spearman')
    for t in ['WCA','A']:
        r['rho_df_vs_'+t]=k.geom_df.corr(k[t],method='spearman')
    r.update({'median_'+var:k[var].median() for var in ['geom_df','geom_avaf','charge_rms_e_cif','mean_N_donors','mean_O_donors']})
    rows.append(r)
pd.DataFrame(rows).to_csv(out/'structural_checks.csv',index=False)
pd.DataFrame(inputs).to_csv(out/'inputs.csv',index=False)
