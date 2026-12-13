"""Retrospective dual-endpoint tolerance and marginal interval-containment sensitivity."""
from pathlib import Path
import argparse,itertools
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--out',type=Path);a=p.parse_args();R=a.root;O=a.out or R/'generated/endpoint_sensitivity';O.mkdir(parents=True,exist_ok=True)
P=pd.read_csv(R/'data/derived/population.csv',float_precision='round_trip').set_index('alias').sort_index();Q=pd.read_csv(R/'data/derived/pairs.csv.gz',float_precision='round_trip');B=pd.read_csv(R/'data/derived/rank_intervals.csv',float_precision='round_trip');stats=[]
for cut in [.01,.025,.05,.1]:
 z=Q[(Q.abs_J<=cut)&(Q.abs_F<=cut)]
 for label,x in [('all',z),('screened',z[z.screened])]:
  s=x.abs_W;stats.append(dict(cut=cut,subset=label,n=len(x),median_W=s.median(),p95_W=s.quantile(.95),max_W=s.max()))
T=pd.DataFrame(stats);ref=pd.read_csv(R/'data/derived/external_tolerance.csv');np.testing.assert_allclose(T[['n','median_W','p95_W','max_W']],ref[['n','median_W','p95_W','max_W']],atol=1e-10,rtol=0);T.to_csv(O/'tolerance.csv',index=False)
Q=Q[Q.dual&Q.screened].copy();box=B.set_index(['state','alias']);print('Rank interval columns:',list(box.columns))
for st,k in [('wca','W'),('lj_only','J'),('full','F')]:
 t=box.loc[st];lo=t['pointwise_lower'];hi=t['pointwise_upper'];xlo=Q.i.map(lo);xhi=Q.i.map(hi);ylo=Q.j.map(lo);yhi=Q.j.map(hi);Q[k+'_box_max_abs']=np.maximum(abs(xlo-yhi),abs(xhi-ylo));Q[k+'_box_min_abs']=np.maximum(0,np.maximum(xlo-yhi,ylo-xhi))
Q['within_both']=(Q.J_box_max_abs<=.05)&(Q.F_box_max_abs<=.05);assert len(Q)==231 and Q.within_both.sum()==2
ref=pd.read_csv(R/'data/derived/external_screened_pairs_diagnostic.csv').set_index(['i','j']).sort_index();z=Q.set_index(['i','j']).sort_index();np.testing.assert_allclose(z[[k+'_box_max_abs' for k in 'WJF']],ref[[k+'_box_max_abs' for k in 'WJF']],atol=1e-10,rtol=0);assert z.within_both.equals(ref.within_both);Q.to_csv(O/'screened_pairs.csv',index=False);print(T.to_string(index=False));print(Q[Q.within_both][['i','j','abs_W','abs_J','abs_F']])
