import argparse, hashlib, json, re, itertools, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy
from scipy.stats import t, spearmanr
from scipy.spatial.distance import pdist, squareform
from scipy.special import logsumexp
ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args(); B=args.root;D=B/'data';T=D/'structural';V=D/'interaction';H=B/'simulation';X=D/'source';ML=B/'ml';O=args.out;O.mkdir(parents=True,exist_ok=True)
read=lambda p,**kw:pd.read_csv(p,float_precision='round_trip',**kw)
checks=[]; summary={};
def check(name,ok,detail=''):
 checks.append(dict(check=name,pass_=bool(ok),detail=str(detail)));return bool(ok)
def close(name,a,b,tol=1e-9):
 a,b=np.asarray(a,float),np.asarray(b,float);err=np.nanmax(np.abs(a-b));return check(name,np.allclose(a,b,atol=tol,rtol=0,equal_nan=True),f'max abs difference {err:.12g}; tolerance {tol}')
def save(d,name):d.to_csv(O/name,index=False)
def sign(lo,hi):return np.where(lo>0,'CO2',np.where(hi<0,'N2','unresolved'))
def interval(v,se,n=3,m=1):
 w=t.ppf(1-.05/(2*m),n-1)*se;return v-w,v+w
manifest=read(B/'MANIFEST.csv');bad=[]
for r in manifest.itertuples():
 f=B/r.path
 if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=r.sha256:bad.append(r.package_path)
assert check('baseline manifest',not bad,bad or f'{len(manifest)} verified')
for f in V.glob('*.csv'):
 if (D/f.name).exists():assert check('duplicate '+f.name,f.read_bytes()==(D/f.name).read_bytes())
p=read(D/'corrected_wca_238.csv').sort_values('alias').set_index('alias');a=read(D/'framework_aliases.csv');assert check('cohort keys',len(p)==238 and p.index.is_unique and p.mof_id.is_unique and set(a.alias)-set(p.index)=={'M081','M189'} and p.mof_id.equals(a.set_index('alias').loc[p.index].mof_id))
P=p[['lnS_wca_corrected','lnS_LJ_unchanged','lnS_full_unchanged','delta_lnS_attr_corrected','delta_lnS_elec_unchanged']].copy();P.columns=['W','J','F','A','E'];assert np.isfinite(P).all().all();assert close('A definition',P.A,P.J-P.W);assert close('E definition',P.E,P.F-P.J)
for c in P: P[c+'_rank']=P[c].rank(ascending=False,method='first').astype(int)
summary['population']={'n':len(P),'medians':P[['W','J','F','A','E']].median().to_dict(),'negative_W':int((P.W<0).sum()),'positive_J':int((P.J>0).sum()),'positive_E':int((P.E>0).sum()),'overlaps':[int(((P.W_rank<=24)&(P.J_rank<=24)).sum()),int(((P.J_rank<=24)&(P.F_rank<=24)).sum())]}
# WCA raw summary reaggregation
import gzip
jobs=pd.DataFrame([json.loads(line) for f in sorted((H/'wca/results').glob('*.jsonl.gz')) for line in gzip.decompress(f.read_bytes()).splitlines()]);spec=read(X/'01C_FROZEN_PRODUCTION_MANIFEST.csv.gz').set_index(['alias','seed_label','gas']);assert check('WCA job inventory',len(jobs)==1428 and (jobs.attempts==1000000).all() and (jobs.status=='COMPLETE').all());assert check('WCA manifest job hashes',all(r.job_config_sha256==spec.loc[(r.alias,r.seed_label,r.gas),'job_config_sha256'] for r in jobs.itertuples()));assert check('WCA paired draws',all(len(z)==2 and z.iloc[0].configuration_draw_hashes==z.iloc[1].configuration_draw_hashes for _,z in jobs.groupby(['alias','seed_label'])))
w=jobs.pivot(index=['alias','seed_label'],columns='gas',values='sum_w')/1e6;b=w.groupby(level=0).mean(); assert close('WCA log ratio',np.log(b.CO2/b.N2),P.W);pr=read(X/'01C_PRECISION_AND_CONVERGENCE.csv').set_index('alias').loc[P.index];ww=w/w.groupby(level=0).transform('mean');assert close('WCA between stream SE',(ww.CO2-ww.N2).groupby(level=0).sem(),pr.SE_between_seed_paired);assert close('WCA registered max',pr[['SE_between_seed_paired','SE_within_raw_paired','SE_within_batch500_paired','SE_within_block10k_paired']].max(axis=1),pr.SE_lnS_registered);assert close('WCA registered population',pr.SE_lnS_registered,p.SE_lnS_registered)
ess=jobs.groupby(['alias','gas']).sum_w.sum()**2/jobs.groupby(['alias','gas']).sum_w2.sum();assert close('WCA ESS CO2',ess.xs('CO2',level=1),pr.pooled_weight_ESS_co2,1e-8);assert close('WCA ESS N2',ess.xs('N2',level=1),pr.pooled_weight_ESS_n2,1e-8);check('WCA gates',(pr.SE_lnS_registered<=.1).all() and ess.min()>=1000 and (pr[['half_CO2_z','half_N2_z','half_lnS_z']].abs()<=4.5).all().all() and (pr.n_seeds_per_gas==3).all());P['W_SE']=pr.SE_lnS_registered;summary['WCA']={'min_ESS':float(ess.min()),'max_238sign_upper':float((P.W+t.ppf(1-.05/476,2)*P.W_SE).max()),'jobs':len(jobs)}
# original native rows
G=read(D/'raspa_final_gas_rows.csv');G['alias']=G.mof_id.map(a.set_index('mof_id').alias);g=G[G.alias.isin(P.index)].copy();assert check('retained native rows',len(G)==2960 and len(g)==2920 and not g.duplicated(['job_id','gas']).any() and g.groupby('job_id').gas.nunique().eq(2).all() and g.groupby('job_id')[['alias','mode','seed']].nunique().eq(1).all().all());g['logK']=np.log(g.kh_mol_kg_Pa);g['rel']=g.native_unc_mol_kg_Pa/g.kh_mol_kg_Pa;assert close('native relative halfwidth',g.rel,g.native_relative_uncertainty);j=g.pivot(index=['alias','mode','seed'],columns='gas',values='logK');u=g.pivot(index=['alias','mode','seed'],columns='gas',values='rel')/2.776;logs=j.CO2-j.N2;by=logs.groupby(level=[0,1]);means=by.mean().unstack();sseed=by.sem().unstack();n=by.size().unstack();sn=(u.CO2+u.N2).groupby(level=[0,1]).apply(lambda x:np.linalg.norm(x)/len(x)).unstack();sr=pd.DataFrame(np.maximum(sn,sseed),index=sn.index,columns=sn.columns);assert close('native J',means.lj_only,P.J);assert close('native F',means.full,P.F)
mx=g.groupby('alias').rel.max();P['flag']=mx>.1;P['max_native_relative_halfwidth']=mx
for c,mode in [('J','lj_only'),('F','full')]:
 P[c+'_seed_SE']=sseed[mode];P[c+'_native_SE']=sn[mode];P[c+'_rank_SE']=sr[mode];P[c+'_n']=n[mode]
P['A_sum_SE']=P.W_SE+P.J_seed_SE;P['E_sum_SE']=P.J_seed_SE+P.F_seed_SE
sd=read(D/'stage_seed_diagnostics_238.csv').set_index('alias').loc[P.index];close('A marginal seed sum',P.A_sum_SE,sd.SE_A_sum_marginal);close('E marginal seed sum',P.E_sum_SE,sd.SE_E_sum_marginal)
rankref=read(X/'03_TOP24_UNCERTAINTY.csv');rr=[]
for c,state,se,ns in [('W','wca',P.W_SE,np.full(len(P),3)),('J','lj_only',P.J_rank_SE,P.J_n),('F','full',P.F_rank_SE,P.F_n)]:
 val=P[c].to_numpy();q=pd.DataFrame({'alias':P.index,'state':state,'point_lnS':val,'SE':se.to_numpy(),'point_rank':P[c+'_rank'].to_numpy()}); ref=rankref[rankref.state==state].set_index('alias').loc[P.index];close(state+' rank SE',q.SE,ref.SE)
 for m,label,col in [(1,'pointwise','pointwise95'),(714,'family','conditional_family95')]:
  lo,hi=interval(val,se.to_numpy(),np.asarray(ns),m);best=1+(lo[None,:]>hi[:,None]).sum(axis=1);worst=(hi[None,:]>=lo[:,None]).sum(axis=1) # self included; strict other upper > lower below
  worst=(hi[None,:]>lo[:,None]).sum(axis=1)
  q[label+'_lower']=lo;q[label+'_upper']=hi;q[label+'_best_rank']=best;q[label+'_worst_rank']=worst;q[label+'_certain_in']=worst<=24;q[label+'_certain_out']=best>24
  close(state+' '+label+' lower',lo,ref[col+'_lower']);close(state+' '+label+' upper',hi,ref[col+'_upper']);check(state+' '+label+' rank boxes',np.array_equal(best,ref[label+'_best_rank']) and np.array_equal(worst,ref[label+'_worst_rank']));P[c+'_'+label+'_best_rank']=best;P[c+'_'+label+'_worst_rank']=worst
 rr.append(q)
ranks=pd.concat(rr,ignore_index=True);save(ranks,'rank_intervals.csv');entrant=P[(P.J_rank>24)&(P.F_rank<=24)];exit_=P[(P.J_rank<=24)&(P.F_rank>24)];summary['native']={'retained_rows':len(g),'flagged':int(P.flag.sum()),'flagged_high_E':int(P.loc[P.E_rank<=24,'flag'].sum()),'flagged_full_top24':int(P.loc[P.F_rank<=24,'flag'].sum()),'flagged_entrants':entrant[entrant.flag].index.tolist(),'entrants':entrant.index.tolist(),'exits':exit_.index.tolist(),'certified_entrants':P[(P.J_family_best_rank>24)&(P.F_family_worst_rank<=24)].index.tolist(),'certified_exits':P[(P.J_family_worst_rank<=24)&(P.F_family_best_rank>24)].index.tolist(),'arithmetic_log_ratio_max_shift':{}}
for mode in ['full','lj_only']:
 k=g[g['mode']==mode].groupby(['alias','gas']).kh_mol_kg_Pa.mean().unstack();summary['native']['arithmetic_log_ratio_max_shift'][mode]=float((np.log(k.CO2/k.N2)-means[mode]).abs().max());check('arithmetic rank top24 '+mode,set((k.CO2/k.N2).nlargest(24).index)==set(means[mode].nlargest(24).index))
P['mof_id']=p.mof_id;save(P.reset_index(),'population.csv')
# native output parser; no engine rerun
native=[]
for f in sorted((H/'raspa').glob('**/output/output*.txt.gz')):
 alias,mode,seed=f.parents[1].name.split('__');txt=gzip.decompress(f.read_bytes()).decode(errors='replace');blocks=txt.split('Henry coefficient based on Rosenbluth weight:')[1:];assert len(blocks)==2
 for gas,block in zip(['CO2','N2'],blocks):
  k,h=map(float,re.search(r'Average Henry coefficient:\s+(\S+) \+/-\s+(\S+) \[mol/kg/Pa\]',block).groups());vals=np.array(re.findall(r'Block\[\s*\d+\]\s+(\S+)',block.split('Average Henry coefficient:')[0]),float);native.append(dict(alias=alias,mode=mode,seed=int(seed[1:]),gas=gas,K=k,h=h,rel=h/k,inferred_t=h*np.sqrt(5)/vals.std(ddof=1),source=str(f.relative_to(B))))
nat=pd.DataFrame(native);save(nat,'native_runs.csv');orig=nat[nat.seed<100000].merge(g,on=['alias','mode','seed','gas']);assert close('native output K',orig.K,orig.kh_mol_kg_Pa,1e-15);assert close('native output halfwidth',orig.h,orig.native_unc_mol_kg_Pa,1e-15);summary['native']['inferred_t_range']=[float(nat.inferred_t.min()),float(nat.inferred_t.max())]
f=nat[(nat.alias=='M085')&(nat['mode']=='full')];coh=[]
for label,z in [('original3',f[f.seed<100000]),('additional6',f[f.seed>100000]),('combined9',f)]:
 k=np.log(z.pivot(index='seed',columns='gas',values='K'));l=k.CO2-k.N2;contrast=l.mean()-P.loc['M085','J']-P.loc['M029','E'];coh.append(dict(cohort=label,n=len(l),seeds=';'.join(map(str,k.index)),CO2_K=np.exp(k.CO2.mean()),N2_K=np.exp(k.N2.mean()),CO2_log_SE=k.CO2.sem(),N2_log_SE=k.N2.sem(),F=l.mean(),F_SE=l.sem(),E=l.mean()-P.loc['M085','J'],contrast=contrast,ratio=np.exp(contrast),CO2_flags=int(((z.gas=='CO2')&(z.rel>.1)).sum()),CO2_max_rel=z[z.gas=='CO2'].rel.max()))
save(pd.DataFrame(coh),'m085.csv');summary['m085']=coh
# switching
s=read(V/'04_SEED_RESULTS.csv',dtype={'state_or_condition':str});c=read(V/'04_INTERACTION_NONADDITIVITY.csv').set_index('alias');curve=read(V/'04_ATTRACTION_SWITCHING.csv');common=s[s.origin.isin(['NEW_AUTHORIZED_01','REUSED_CONFIG_CORNER_CROSS_SCORE'])];inter=s[s.origin=='NEW_AUTHORIZED_INTERIOR_LAMBDA'];assert check('phase4 keys and attempts',not s.duplicated(['alias','seed_label','origin','state_or_condition']).any() and len(common)==96 and len(inter)==168 and (common[['CO2_n','N2_n']]==1e6).all().all() and (inter[['CO2_n','N2_n']]==2e5).all().all());assert close('phase4 seed L',common.L,common.CO2_logB-common.N2_logB);assert close('interior seed L',inter.L,inter.CO2_logB-inter.N2_logB)
def agg(z):
 v=z.L.mean(); a=z.L.sem();b=np.linalg.norm(z.SE_L_raw)/len(z);cc=np.linalg.norm(z.SE_L_block10k)/len(z);return v,max(a,b,cc),a,b,cc
sw=[];gr=[];cr=[]
for alias,z in common.groupby('alias'):
 row=c.loc[alias];corner={k:agg(b) for k,b in z.groupby('state_or_condition')};q={'alias':alias};L00,SE00,*_=corner['00'];L01,SE01,*_=corner['01'];L10=P.loc[alias,'J'];L11=P.loc[alias,'F'];rev=z.pivot(index='seed_label',columns='state_or_condition',values='L');E0=rev['01']-rev['00'];Ic=rev['11']-rev['10']-rev['01']+rev['00'];rse=max(E0.sem(),row.E_before_LJ_SE_raw,row.E_before_LJ_SE_block10k);ise=max(Ic.sem(),row.I_common_SE_raw,row.I_common_SE_block10k);iref=L11-L10-E0.mean();refse=P.loc[alias,'J_rank_SE']+P.loc[alias,'F_rank_SE']+rse
 q.update(L00=L00,L01=L01,L10=L10,L11=L11,L00_SE=SE00,L01_SE=SE01,L01_SE_between=corner['01'][2],L01_SE_raw=corner['01'][3],L01_SE_block10k=corner['01'][4],L00_minus_population_W=L00-P.loc[alias,'W'],E0=E0.mean(),E1=L11-L10,A0=L10-L00,A1=L11-L01,E0_SE=rse,E0_SE_between=E0.sem(),E0_SE_raw=row.E_before_LJ_SE_raw,E0_SE_block10k=row.E_before_LJ_SE_block10k,I_reference=iref,I_reference_SE=refse,I_common=Ic.mean(),I_common_SE=ise,I_common_SE_between=Ic.sem(),I_common_SE_raw=row.I_common_SE_raw,I_common_SE_block10k=row.I_common_SE_block10k,full_cross_score_minus_original=corner['11'][0]-L11,full_qualification=row.full_reliability_qualification,CO2_full_ESS=row.CO2_full_cross_score_pooled_ESS,reverse_precision_pass=row.reverse_precision_pass,full_cross_score_precision_pass=row.full_cross_score_precision_pass)
 for gas in ['CO2','N2']:
  v=z.pivot(index='seed_label',columns='state_or_condition',values=gas+'_logB');q[gas+'_I_common']=(v['11']-v['10']-v['01']+v['00']).mean();q[gas+'_E0']=(v['01']-v['00']).mean()
 close(alias+' gas I closure',q['CO2_I_common']-q['N2_I_common'],q['I_common']);
 for name,val,se in [('L01',L01,SE01),('L00',L00,SE00),('I_reference',iref,refse),('I_common',Ic.mean(),ise)]:
  for m,tag in [(1,'point'),(8,'family8')]:
   lo,hi=interval(val,se,m=m);q[name+'_'+tag+'_lo']=lo;q[name+'_'+tag+'_hi']=hi;q[name+'_'+tag+'_sign']=str(sign(lo,hi))
 for key,val in [('L00',L00),('L01',L01),('E_before_LJ',E0.mean()),('E_before_LJ_SE',rse),('I_reference',iref),('I_SE_unknown_cross_state_cov_bound',refse),('I_common_pose',Ic.mean()),('I_common_SE',ise),('I_common_SE_between',Ic.sem()),('I_cov_bound_family95_lower',q['I_reference_family8_lo']),('I_common_family95_lower',q['I_common_family8_lo'])]:close(alias+' '+key,val,row[key])
 sw.append(q)
 for lam in [0,.05,.10,.20,.35,.50,.70,.85,1]:
  old=curve[(curve.alias==alias)&(curve.lambda_value==lam)].iloc[0];v,se,bs,rs,bl=corner['00'] if lam==0 else (L10,P.loc[alias,'J_rank_SE'],P.loc[alias,'J_seed_SE'],np.nan,np.nan) if lam==1 else agg(inter[(inter.alias==alias)&(inter.state_or_condition==f'lambda_{round(lam*100):03d}')]);lo,hi=interval(v,se);fl,fh=interval(v,se,m=72);gr.append(dict(alias=alias,lambda_value=lam,L=v,SE=se,SE_between=bs,SE_raw=rs,SE_block10k=bl,point_lo=lo,point_hi=hi,family_lo=fl,family_hi=fh,point_sign=str(sign(lo,hi)),family_sign=str(sign(fl,fh)),origin=old.origin,precision_pass=old.precision_pass,unresolved=old.unresolved,CO2_ESS=old.CO2_pooled_ESS,N2_ESS=old.N2_pooled_ESS,half_z=old.half_z));close(f'{alias} lambda {lam} L',v,old.L);close(f'{alias} lambda {lam} SE',se,old.SE);close(f'{alias} lambda {lam} family lower',fl,old.family95_lower)
SW=pd.DataFrame(sw);GR=pd.DataFrame(gr);save(SW,'switching.csv');save(GR,'grid.csv')
for alias,z in GR.groupby('alias'):
 def bracket(tag):
  pairs=[(b.lambda_value-a.lambda_value,a.lambda_value,b.lambda_value) for a in z.itertuples() for b in z.itertuples() if getattr(a,tag+'_hi')<0 and getattr(b,tag+'_lo')>0 and a.lambda_value<b.lambda_value];return min(pairs)[1:] if pairs else (np.nan,np.nan)
 cr.append(dict(alias=alias,point_bracket=bracket('point'),family_bracket=bracket('family')))
save(pd.DataFrame(cr),'crossings.csv');summary['switching']={'L01_signs':dict(zip(SW.alias,SW.L01_family8_sign)),'I_reference_positive':int((SW.I_reference_family8_sign=='CO2').sum()),'I_common_positive':int((SW.I_common_family8_sign=='CO2').sum()),'crossings':cr}
# pairs
ix,jx=np.triu_indices(len(P),1);pairs=pd.DataFrame(dict(i=P.index[ix],j=P.index[jx]));
for key in ['W','J','F','A','E']:
 pairs['d'+key]=P[key].to_numpy()[ix]-P[key].to_numpy()[jx];pairs['abs_'+key]=pairs['d'+key].abs()
pairs['D']=np.hypot(pairs.dA,pairs.dE);pairs['screened']=~(P.flag.to_numpy()[ix]|P.flag.to_numpy()[jx]);near=pairs.sort_values(['abs_F','i','j']).head(1411);pairs['near']=pairs.index.isin(near.index);pairs['dual']=(pairs.abs_F<=.05)&(pairs.abs_J<=.05);ref=read(D/'endpoint_pairs_native_warning_screen.csv');assert check('near screened membership',set(zip(pairs[pairs.near&pairs.screened].i,pairs[pairs.near&pairs.screened].j))==set(tuple(sorted(x)) for x in zip(ref.alias_1,ref.alias_2)));ps=[]
for label,mask in [('near',pairs.near),('near_screened',pairs.near&pairs.screened),('dual',pairs.dual),('dual_screened',pairs.dual&pairs.screened)]:
 z=pairs[mask];q=dict(set=label,n=len(z),distinct=len(set(z.i)|set(z.j)),D_gt_1=int((z.D>1).sum()),D_gt_1_distinct=len(set(z[z.D>1].i)|set(z[z.D>1].j)));ex=z[(z.i=='M045')&(z.j=='M154')];q['example_rank_W']=int((z.abs_W>ex.abs_W.iloc[0]).sum()+1) if len(ex) else np.nan
 for key in ['abs_W','abs_A','D']:
  m=z.loc[z[key].idxmax()];q.update({key+'_median':z[key].median(),key+'_p95':z[key].quantile(.95),key+'_max':m[key],key+'_max_pair':m.i+'/'+m.j,key+'_max_ties':int((z[key]==m[key]).sum())})
 ps.append(q)
save(pairs,'pairs.csv');save(pd.DataFrame(ps),'pair_summary.csv');example=pairs[(pairs.i=='M045')&(pairs.j=='M154')].iloc[0];summary['pairs']={'rho_A_J':spearmanr(P.A,P.J).statistic,'rho_D_J_near':spearmanr(near.D,near.abs_J).statistic,'sets':ps,'example':example.to_dict(),'example_W_SE_sum':float(P.loc[['M045','M154'],'W_SE'].sum())}
# geometry matches
desc=read(ML/'03_DESCRIPTOR_DEFINITIONS.csv');geo=read(ML/'mechanism_238_authoritative.csv').set_index('mof_id').loc[p.mof_id];geo.index=P.index;match=geo[desc[desc.matching9].sort_values('matching_order').column];dist=squareform(pdist((match-match.mean())/match.std(ddof=0)));np.fill_diagonal(dist,np.inf);i=P.index.get_loc('M029');jj=P.index.get_loc('M085');check('mutual nearest geometry',dist[i].argmin()==jj and dist[jj].argmin()==i);summary['geometry']={'distance':float(dist[i,jj]),'W_gap':abs(P.W.M029-P.W.M085),'W_SE_quadrature':float(np.hypot(P.W_SE.M029,P.W_SE.M085))}
# ML fixed predictions
orig=read(ML/'03_ML_OOF.csv').merge(p.reset_index()[['alias','mof_id']],validate='many_to_one').rename(columns={'training_fold_median_prediction':'baseline'});orig.target=orig.target.map({'lnS_wca':'W','delta_lnS_attr':'A','delta_lnS_elec':'E','lnS_full':'F'});orig['grouping']='original238';orig['split']='random';other=read(ML/'ml_oof.csv');other.target=other.target.replace({'WCA':'W','full':'F'});OO=pd.concat([orig,other],ignore_index=True);scores=[]
def score(z,grouping,split,target,panel,unit,subset):
 y=z.observed;e=z.predicted-y;be=z.baseline-y;mae=e.abs().mean();bm=be.abs().mean();den=((y-y.mean())**2).sum();scores.append(dict(grouping=grouping,split=split,target=target,panel=panel,unit=unit,subset=subset,n=len(z),MAE=mae,baseline_MAE=bm,ratio=mae/bm if bm else np.nan,skill=1-mae/bm if bm else np.nan,R2=1-(e**2).sum()/den if den else np.nan,bias=e.mean(),SSE=(e**2).sum()))
for (group,split,target,panel),z in OO.groupby(['grouping','split','target','panel']):
 assert check(f'OOF keys {group}/{split}/{target}/{panel}',z.alias.is_unique);assert close(f'OOF target {group}/{split}/{target}/{panel}',z.observed,P.loc[z.alias,target]);score(z,group,split,target,panel,'framework','all')
 for fold,te in z.groupby('fold'):
  tr=z[z.fold!=fold];assert close(f'fold median {group}/{split}/{target}/{panel}/{fold}',te.baseline,np.full(len(te),tr.observed.median()));assert split!='grouped' or check(f'group disjoint {group}/{target}/{panel}/{fold}',not(set(tr.group)&set(te.group)));score(te,group,split,target,panel,'fold',str(fold))
 if target=='E' and group=='original238':
  score(z[~z.alias.map(P.flag)],group,split,target,panel,'framework','unflagged');score(z[z.alias.map(P.E_rank)<=24],group,split,target,panel,'framework','top24_E')
 if target=='E' and split=='grouped':
  for lab,sub in z.groupby('group'):score(sub,group,split,target,panel,'label',str(lab))
  m=(z.predicted-z.observed).abs().groupby(z.group).mean().mean();bm=(z.baseline-z.observed).abs().groupby(z.group).mean().mean();scores.append(dict(grouping=group,split=split,target=target,panel=panel,unit='equal_label',subset='all',n=z.group.nunique(),MAE=m,baseline_MAE=bm,ratio=m/bm,skill=1-m/bm))
  if group.startswith('all_topology'):
   for label,sub in [('fsc',z[z.group=='fsc']),('other',z[z.group!='fsc'])]:score(sub,group,split,target,panel,'framework',label)
for (group,split,target),z in OO.groupby(['grouping','split','target']):
 if z.panel.nunique()>1:assert check('matched folds '+group+'/'+split+'/'+target,z.groupby('alias').fold.nunique().eq(1).all() and z.groupby('alias').panel.nunique().eq(z.panel.nunique()).all())
SC=pd.DataFrame(scores);save(SC,'ml_scores.csv');meta=read(T/'cohort_metadata_join.csv');top='all_topology_lists:Crystalnet';metal='mc-clusters:cluster_id';gc=pd.crosstab(meta[top].fillna('missing'),meta[metal].fillna('missing').astype(str));gc.to_csv(O/'group_counts.csv');fsc=meta[meta[top]=='fsc'];train=meta[meta[top].notna()&(meta[top]!='fsc')];zz=other[(other.grouping==top)&(other.split=='grouped')&(other.target=='E')&(other.panel=='combined')];e2=(zz.predicted-zz.observed)**2;top24=P.E_rank<=24;summary['ML']={'fsc_n':len(fsc),'other_n':len(train),'fsc_metal_ids':sorted(fsc[metal].dropna().unique().tolist()),'overlap_metal_ids':sorted(set(fsc[metal].dropna())&set(train[metal].dropna())),'fsc_SSE_fraction':float(e2[zz.group=='fsc'].sum()/e2.sum()),'top24_E_variation':float(((P.E-P.E.mean())**2)[top24].sum()/((P.E-P.E.mean())**2).sum())}
# source scope checks: spatial fields, sensitivity and contacts
sp=[]
for f in sorted((H/'spatial').glob('*/field.npz')):
 v=np.load(f)['log_weight'].ravel();w=np.sort(np.exp(v-logsumexp(v)))[::-1];sp.append(dict(field=f.parent.name,n=len(v),logmean=logsumexp(v)-np.log(len(v)),voxels50=np.searchsorted(w.cumsum(),.5)+1,top1pct_mass=w[:int(np.ceil(len(v)*.01))].sum()))
save(pd.DataFrame(sp),'spatial_checks.csv');check('11 fields',len(sp)==11)
params=read(V/'05_MODEL_PARAMETERS.csv');states=read(V/'05_STATE_RESULTS.csv');r=read(V/'05_PANEL_RANKINGS.csv');save(states,'model_sensitivity_source.csv');summary['scope']={'spatial_fields':len(sp),'phase5_models':states.model.unique().tolist(),'phase5_status_counts':states.status.value_counts().to_dict()}
# source feature checks, no refits
cols=desc.sort_values('ML14_order').column.tolist();assert check('14 geometry features',len(cols)==14 and set(cols)<=set(geo.columns));q=read(ML/'03_CHARGE_FEATURES.csv');assert check('charge cohort',len(q)==238 and q.alias.is_unique and q.mof_id.is_unique);forbidden={'alias','mof_id','E','A','WCA','full','fold',top,metal};assert check('feature exclusion',not(set(cols+['charge_min_e','charge_max_e','charge_rms_e'])&forbidden))
# Explicit acceptance comparisons to the external brief, after all computations.
assert check('population signs and shortlist overlap',summary['population']['negative_W']==238 and summary['population']['positive_J']==238 and summary['population']['positive_E']==238 and summary['population']['overlaps']==[0,17])
check('native flags all full',set(g[g.rel>.1]['mode'])=={'full'});check('native flag counts',summary['native']['flagged']==52 and summary['native']['flagged_high_E']==9 and len(summary['native']['flagged_entrants'])==3);check('rank turnover and certification',len(entrant)==len(exit_)==7 and not summary['native']['certified_entrants'] and not summary['native']['certified_exits']);check('M084/M085 full marginal boxes',tuple(P.loc['M084',['F_pointwise_best_rank','F_pointwise_worst_rank']])==(9,28) and tuple(P.loc['M085',['F_pointwise_best_rank','F_pointwise_worst_rank']])==(2,14));
for a1,a2 in [('M084','M171'),('M123','M173')]:
 ss=P.loc[[a1,a2],'F_rank_SE'];summary.setdefault('pair_SE',{})[a1+'/'+a2]={'individual':ss.tolist(),'quadrature':float(np.linalg.norm(ss)),'sum':float(ss.sum())}
summary['M112']={'E':float(P.E.M112),'E_SE':float(P.E_sum_SE.M112)}
mg=j.groupby(level=[0,1]).mean();gasdiff=(mg.loc[('M085','full')]-mg.loc[('M085','lj_only')])-(mg.loc[('M029','full')]-mg.loc[('M029','lj_only')]);summary['native']['original_gas_contrasts']=gasdiff.to_dict();close('original gas contrast closure',gasdiff.CO2-gasdiff.N2,coh[0]['contrast']);mref=read(D/'M085_ELECTROSTATIC_UPDATE.csv');close('M085 cohort contrasts',[z['contrast'] for z in coh],mref.M085_minus_M029_E);close('M085 ratios',[z['ratio'] for z in coh],mref.electrostatic_enhancement_contrast);check('fresh M085 CO2 flag',coh[1]['CO2_flags']==6 and abs(coh[1]['CO2_max_rel']-.46313)<.00001)
# Joint 16 endpoint family is a supplementary check, distinct from planned eight-L01 family.
for state in ['L00','L01']:
 lo,hi=interval(SW[state],SW[state+'_SE'],m=16);SW[state+'_family16_lo']=lo;SW[state+'_family16_hi']=hi;SW[state+'_family16_sign']=sign(lo,hi)
save(SW,'switching.csv');summary['switching']['joint16_reversals']=SW[(SW.L00_family16_sign=='N2')&(SW.L01_family16_sign=='CO2')].alias.tolist();check('reverse preference classifications',summary['switching']['L01_signs']=={'M002':'unresolved','M029':'N2','M043':'N2','M084':'CO2','M085':'CO2','M089':'unresolved','M171':'N2','M192':'N2'});check('I resolved counts',summary['switching']['I_reference_positive']==5 and summary['switching']['I_common_positive']==7);check('all .05 family negative',(GR[GR.lambda_value==.05].family_sign=='N2').all());check('point brackets',all(z['point_bracket']==(.1,.2) for z in cr));check('family brackets',all(z['family_bracket']==((.1,.2) if z['alias'] in ['M084','M085'] else (.05,.35) if z['alias']=='M171' else (.05,.2)) for z in cr));check('near pair summaries',ps[0]['n']==1411 and ps[1]['n']==895 and ps[0]['D_gt_1']==50 and ps[1]['D_gt_1']==29 and ps[1]['D_gt_1_distinct']==33);summary['pairs']['example_W_to_sum_SE']=float(example.abs_W/P.loc[['M045','M154'],'W_SE'].sum());summary['pairs']['screened_max_example']=pairs[(pairs.i=='M022')&(pairs.j=='M088')].iloc[0].to_dict()
# Validate all source per-fold metrics for matched split designs and labels against metadata.
for group,split in other[['grouping','split']].drop_duplicates().itertuples(index=False,name=None):
 z=other[(other.grouping==group)&(other.split==split)&(other.target=='E')&(other.panel=='combined')];lab=meta.set_index('alias').loc[z.alias,group];check('group labels '+group+'/'+split,all(str(a)==str(b) for a,b in zip(lab,z.group)))
origE=SC[(SC.grouping=='original238')&(SC.target=='E')];ff=origE[origE.unit=='fold'].pivot(index='subset',columns='panel',values='MAE');check('all five charge gains',(ff.combined<ff.geometry).all());summary['ML']['five_fold_gains']=(ff.geometry-ff.combined).to_dict();summary['ML']['fsc_mean_observed']=float(zz[zz.group=='fsc'].observed.mean());summary['ML']['fsc_mean_predicted']=float(zz[zz.group=='fsc'].predicted.mean())
for (target,features),q0 in read(D/'v6_reported_phase3_metrics.csv').groupby(['target','features']):
 key={'lnS_wca':'W','delta_lnS_attr':'A','delta_lnS_elec':'E','lnS_full':'F'}.get(target,target);z=SC[(SC.grouping=='original238')&(SC.target==key)&(SC.panel==features)&(SC.unit=='framework')&(SC.subset=='all')];
 if len(z)==1:close('original reported MAE '+target+'/'+features,z.MAE.iloc[0],q0.MAE.iloc[0]);close('original reported R2 '+target+'/'+features,z.R2.iloc[0],q0.R2.iloc[0])
# Direct CIF charge checks and local geometry; source-level no masks claim.
for r0 in q.itertuples():
 f0=B/'structures'/'original_CIFs'/(r0.mof_id+'_repeat.cif');assert hashlib.sha256(f0.read_bytes()).hexdigest()==r0.cif_sha256;lines=f0.read_text().split('_atom_type_partial_charge')[-1].strip().splitlines();v=[l.split() for l in lines if l.strip()];charges=np.array([float(l[-1]) for l in v]);assert np.allclose([charges.min(),charges.max(),np.sqrt((charges**2).mean())],[r0.charge_min_e,r0.charge_max_e,r0.charge_rms_e],atol=1e-9,rtol=0)
check('238 CIF charge descriptors',True);check('Phase5 six guest cases',states[(states.model=='TraPPE')&(states.status=='COMPLETE')].alias.nunique()==6);check('Phase5 EQeq blocked',states[states.model=='periodic_EQeq'].status.eq('BLOCKED').all());check('Phase5 point orders unchanged',all(set(z.model)=={'TraPPE','baseline'} and z[z.model=='TraPPE'].sort_values('point_rank').alias.tolist()==z[z.model=='baseline'].sort_values('point_rank').alias.tolist() for _,z in r.groupby('target')))
summary['scope']['M084_TraPPE_full_CO2_ESS']=float(states[(states.alias=='M084')&(states.model=='TraPPE')&(states.state=='full')].CO2_pooled_ESS.iloc[0]);summary['scope']['M085_full_CO2_voxels50']=int(pd.DataFrame(sp).set_index('field').loc['M085_CO2_full_0.75A_32768orient','voxels50']);summary['scope']['external_validation_qualified']=int(read(V/'05_LITERATURE_COMPARABILITY.csv').qualified_external_validation.sum())
save(pd.DataFrame(checks),'checks.csv');summary['checks']={'total':len(checks),'failed':[r for r in checks if not r['pass_']]};summary['versions']={'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__};(O/'summary.json').write_text(json.dumps(summary,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)));print(json.dumps(summary,indent=2,default=str))
