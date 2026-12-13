"""Registered population precision rule and gas-paired covariance estimators."""
from pathlib import Path
import math,json
import numpy as np
from scipy.stats import t
from state_io import BASE,ROOT,object_hash,verify_result,sha
RULES=dict(version='P01_PHASE1C_FROZEN_V1',initial_seeds=3,extension_tiers=[6,9,12],maximum_seeds_per_gas=12,attempts_per_job=1000000,chunk_size=10000,batch_size=500,fixed_block_size=10000,temperature_K=298.,primary_SE_lnS_target=.10,SE_definition='max of between-seed paired delta-method SE, paired500-batch MCSE, paired10k-block MCSE, and paired raw-weight MCSE',minimum_pooled_weight_concentration_ESS_per_gas=1000.,stationarity_guard_z=4.5,stationarity_checks=['CO2 first-half versus second-half mean B','N2 first-half versus second-half mean B','paired lnS first-half versus second-half'],stationarity_definition='Disjoint halves; within-half paired10k blocks; abs(shift)<=4.5*SE(shift). Zero variance requires exact zero shift.',sign_interval='lnS +/- t_0.975(n_seed-1)*registered_SE; sign resolution is reported, not an acceptance/extension requirement',extension_trigger='Either nonpositive pooled B, registered SE>0.10, pooled ESS<1000 in either gas, or stationarity guard failure. Extend both gases by3 seeds only for failing frameworks after whole initial cohort completes.',no_early_stop=True,no_sign_agreement_stop=True,seed_labels=list(range(58101,58113)),rng_algorithm='NumPy PCG64(SeedSequence([20261114,panel_index,seed_label]))',gas_coupling='Same entropy and chunk draw schedule for both gases; paired within each framework/replicate. Distinct framework/replicate entropy -> separate streams.',population_uncertainty='Sampling SE only; no force-field accuracy or inaccessible-pocket validation is inferred.')
def paired_variance(x,y,mx,my):
 d=np.asarray(x)/mx-np.asarray(y)/my
 return float(d.var(ddof=1)/len(d))
def assess_vectors(alias,mof_id,co2,n2,results,include_raw=True):
 """Inputs are equal-length matched original-model uniform-configuration runs."""
 n=len(co2);assert n==len(n2) and n in [3,6,9,12]
 x=np.array([float(z.mean()) for z in co2]);y=np.array([float(z.mean()) for z in n2]);mx=float(x.mean());my=float(y.mean());reasons=[]
 base=dict(alias=alias,mof_id=mof_id,n_seeds_per_gas=n,attempts_per_seed=1000000,seeds=';'.join(str(58101+i) for i in range(n)),B_co2=mx,B_n2=my,stage=n)
 if mx<=0 or my<=0:
  return dict(**base,precision_pass=False,failure_reasons='NONPOSITIVE_POOLED_FACTOR',SE_lnS=None,lnS=None,S=None,sign95='UNRESOLVED',pooled_ESS_co2=0.,pooled_ESS_n2=0.)
 L=math.log(mx/my);varseed=paired_variance(x,y,mx,my);covseed=float(np.cov(x,y,ddof=1)[0,1]);mc500=0.;mc10k=0.;mcraw=0.;covraw=0.;covblock=0.;half={g:[[],[]] for g in ['CO2','N2']};prefix={}
 for i,(a,b) in enumerate(zip(co2,n2)):
  assert len(a)==len(b)==1000000
  ba=a.reshape(2000,500).mean(axis=1);bb=b.reshape(2000,500).mean(axis=1);ca=ba.reshape(100,20).mean(axis=1);cb=bb.reshape(100,20).mean(axis=1)
  mc500+=paired_variance(ba,bb,mx,my)/(n*n);mc10k+=paired_variance(ca,cb,mx,my)/(n*n)
  if include_raw:
   mcraw+=paired_variance(a,b,mx,my)/(n*n);covraw+=float((np.dot(a,b)-float(a.sum())*float(b.sum())/len(a))/(len(a)-1)/len(a))/(n*n)
  covblock+=float(np.cov(ca,cb,ddof=1)[0,1]/len(ca))/(n*n)
  for g,v in [('CO2',ca),('N2',cb)]:half[g][0].extend(v[:50].tolist());half[g][1].extend(v[50:].tolist())
 se=max(math.sqrt(max(varseed,0)),math.sqrt(max(mc500,0)),math.sqrt(max(mc10k,0)),math.sqrt(max(mcraw,0)))
 for k in [250000,500000,750000,1000000]:
  ax=float(np.mean([float(a[:k].mean()) for a in co2]));by=float(np.mean([float(b[:k].mean()) for b in n2]));prefix[str(k)]=dict(B_co2=ax,B_n2=by,lnS=math.log(ax/by) if ax>0 and by>0 else None)
 guards={}
 for g in ['CO2','N2']:
  a=np.asarray(half[g][0]);b=np.asarray(half[g][1]);d=float(b.mean()-a.mean());s=math.sqrt(float(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b)));z=abs(d)/s if s else (0. if d==0 else None);guards[g]=dict(difference=d,SE=s,z=z,passed=z is not None and z<=RULES['stationarity_guard_z'])
 a=np.asarray(half['CO2'][0]);b=np.asarray(half['N2'][0]);c=np.asarray(half['CO2'][1]);d=np.asarray(half['N2'][1])
 if min(a.mean(),b.mean(),c.mean(),d.mean())<=0:guards['lnS']=dict(difference=None,SE=None,z=None,passed=False)
 else:
  zshift=math.log(c.mean()/d.mean())-math.log(a.mean()/b.mean());sz=math.sqrt(paired_variance(a,b,a.mean(),b.mean())+paired_variance(c,d,c.mean(),d.mean()));z=abs(zshift)/sz if sz else (0. if zshift==0 else None);guards['lnS']=dict(difference=zshift,SE=sz,z=z,passed=z is not None and z<=RULES['stationarity_guard_z'])
 sums={}
 for g in ['CO2','N2']:
  s=sum(z['sum_w'] for z in results[g]);s2=sum(z['sum_w2'] for z in results[g]);sums[g]=s*s/s2 if s2 else 0.
 if se>RULES['primary_SE_lnS_target']:reasons.append('SE_LNS_GT_0P10')
 for g in ['CO2','N2']:
  if sums[g]<RULES['minimum_pooled_weight_concentration_ESS_per_gas']:reasons.append(g+'_POOLED_WEIGHT_ESS_LT_1000')
 for g,v in guards.items():
  if not v['passed']:reasons.append(g+'_HALF_STATIONARITY_GUARD')
 halfwidth=float(t.ppf(.975,n-1)*se);lo=L-halfwidth;hi=L+halfwidth
 return dict(**base,lnB_co2=math.log(mx),lnB_n2=math.log(my),lnS=L,S=math.exp(L),SE_B_co2_between_seed=float(x.std(ddof=1)/math.sqrt(n)),SE_B_n2_between_seed=float(y.std(ddof=1)/math.sqrt(n)),cov_B_co2_n2_between_seed=covseed,cov_mean_B_co2_n2_between_seed=covseed/n,cov_mean_B_co2_n2_within_raw=covraw,cov_mean_B_co2_n2_within_10k_blocks=covblock,SE_lnS_between_seed_paired=math.sqrt(max(varseed,0)),SE_lnS_within_paired_batch500=math.sqrt(max(mc500,0)),SE_lnS_within_paired_block10k=math.sqrt(max(mc10k,0)),SE_lnS_within_paired_raw=math.sqrt(max(mcraw,0)),SE_lnS=se,CI95_lower=lo,CI95_upper=hi,sign95='N2_FAVORED' if hi<0 else 'CO2_FAVORED' if lo>0 else 'UNRESOLVED',pooled_ESS_co2=sums['CO2'],pooled_ESS_n2=sums['N2'],stationarity=guards,prefix=prefix,precision_pass=not reasons,failure_reasons=';'.join(reasons),uncertainty_note='Primary SE is conservative max of registered components; n independent seeded streams, paired gas configurations. t interval descriptive and model-bound; sign uncertainty does not trigger extension by itself.')
def assess_folder_pairs(alias,mof_id,job_specs):
 arrays={'CO2':[],'N2':[]};results={'CO2':[],'N2':[]}
 try:
  for gas in ['CO2','N2']:
   for spec in sorted([x for x in job_specs if x['alias']==alias and x['gas']==gas],key=lambda x:x['seed_label']):
    folder=ROOT/spec['folder'];r=verify_result(folder,spec);assert r is not None
    results[gas].append(r);arrays[gas].append(np.load(folder/'weights.npy',mmap_mode='r'))
  assert len(results['CO2'])==len(results['N2'])
  for a,b in zip(results['CO2'],results['N2']):
   assert a['stream_id']==b['stream_id'] and a['rng_final_state_sha256']==b['rng_final_state_sha256'] and a['configuration_draw_hashes']==b['configuration_draw_hashes'],'Gas common-configuration mismatch'
  result=assess_vectors(alias,mof_id,arrays['CO2'],arrays['N2'],results)
  result['job_result_sha256']={str((ROOT/x['folder']/'result.json').relative_to(ROOT)):sha(ROOT/x['folder']/'result.json') for x in job_specs if x['alias']==alias}
  return result
 finally:arrays.clear()
