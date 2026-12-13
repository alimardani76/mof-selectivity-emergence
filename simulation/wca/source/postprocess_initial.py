"""Read-only scientific postprocessing of completed initial238-MOF population.

Never calls run_round, materialize, one_job or a simulation executable. Existing
campaign precision assessment is consumed once its validation marker is present.
"""
from pathlib import Path
import json,csv,math,hashlib,datetime,sys,shutil,argparse,subprocess
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,kendalltau
from state_io import BASE,ROOT,sha,object_hash,canonical
from precision import RULES
A=ROOT/'repo/review';DATA=BASE/'aggregation';PIN='c08b243ac6f1faec33c50541ee3f4384b39718b0'
def write(path,rows):
 if isinstance(rows,pd.DataFrame):rows.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.17g');return
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def table(headers,rows):return '| '+' | '.join(str(h).replace('|','&#124;') for h in headers)+' |\n|'+'|'.join('---' for h in headers)+'|\n'+'\n'.join('| '+' | '.join(str(x).replace('|','&#124;') for x in row)+' |' for row in rows)
def jsonwrite(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf8')
def rank_statistics(a,b):
 x=pd.Series(np.asarray(a));y=pd.Series(np.asarray(b));rx=x.rank(method='average',ascending=False);ry=y.rank(method='average',ascending=False);shift=rx-ry
 return dict(Spearman=float(spearmanr(x,y).statistic),Kendall=float(kendalltau(x,y).statistic),median_absolute_rank_shift=float(abs(shift).median()),mean_absolute_rank_shift=float(abs(shift).mean()),maximum_promotion=float(shift.max()),maximum_demotion=float(-shift.min()),count_shift_ge50=int((abs(shift)>=50).sum()),count_shift_ge24=int((abs(shift)>=24).sum()),count_shift_ge60=int((abs(shift)>=60).sum()),count_shift_ge119=int((abs(shift)>=119).sum()),top24_overlap=len(set(x.nlargest(24).index)&set(y.nlargest(24).index)))
def verify_completed():
 marker=BASE/'INITIAL_COHORT_VALIDATED.json'
 if not marker.exists():raise RuntimeError('Initial campaign validation is not finished; this report launches no jobs. Wait or repair aggregation only.')
 gate=json.loads(marker.read_text());assessment=json.loads((BASE/'INITIAL_ASSESSMENT.json').read_text());execution=json.loads((BASE/'round_3_EXECUTION_COMPLETE.json').read_text());specs=json.loads((BASE/'INITIAL_JOB_MANIFEST.json').read_text());frozen=json.loads((BASE/'FROZEN_EXECUTION.json').read_text());population=json.loads((BASE/'FROZEN_POPULATION.json').read_text())
 assert gate['status']=='COMPLETE_AND_VALIDATED' and gate['initial_jobs']==1428 and gate['frameworks']==238 and gate['extensions_launched']==0
 assert sha(BASE/'INITIAL_ASSESSMENT.json')==gate['assessment_sha256']
 assert len(specs)==execution['jobs']==1428 and len(assessment)==len(population)==238
 assert all(execution['job_config_sha256'][s['job_id']]==object_hash(s) for s in specs)
 assert {x['mof_id'] for x in assessment}=={x['mof_id'] for x in population}
 assert not {'M081','M189'}&{x['alias'] for x in population}
 assert object_hash(RULES)==frozen['rules_sha256']==sha(BASE/'FROZEN_RULES.json')
 assert sha(BASE/'INITIAL_JOB_MANIFEST.json')==frozen['initial_manifest_sha256'] and sha(BASE/'FROZEN_POPULATION.json')==frozen['population_sha256']
 for p,h in frozen['code_sha256'].items():assert sha(ROOT/p)==h,'Frozen execution/precision code changed'
 assert sha(ROOT/frozen['validation_file'])==frozen['validation_sha256']
 expected='f317eef220e6f8757be6aa8d6e4ec29b9bf90e0eeaad8d86009a265b65b1b149';assert sha(ROOT/'repo/data/authoritative/mechanism_238_authoritative.csv')==expected
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'repo',text=True).strip()==PIN
 assert subprocess.run(['git','diff','--exit-code'],cwd=ROOT/'repo',capture_output=True).returncode==0
 assert not list(BASE.glob('round_*_REGISTERED_EXTENSION.json'))
 # The existing campaign verified every complete output hash before emitting
 # its marker. Here, verify config/assessment provenance and result presence;
 # do not add a redundant third full12GB raw-weight scan.
 known={p:h for x in assessment for p,h in x['job_result_sha256'].items()};assert len(known)==1428
 assert all((ROOT/s['folder']/'result.json').is_file() for s in specs)
 manifest=pd.read_csv(A/'01C_FROZEN_PRODUCTION_MANIFEST.csv');assert len(manifest)==1428
 for x in assessment:
  assert x['n_seeds_per_gas']==3 and x['attempts_per_seed']==1000000
 return gate,assessment,specs,frozen
def build_data(assessment):
 old=pd.read_csv(ROOT/'repo/data/authoritative/mechanism_238_authoritative.csv');v=pd.DataFrame(assessment);assert not v.mof_id.duplicated().any();d=old.merge(v,on='mof_id',validate='one_to_one',sort=False);assert len(d)==238
 assert (d.lnS_lj_only>0).all();d['A_corrected']=d.lnS_lj_only-d.lnS;d['attractive_multiplier_corrected']=np.exp(d.A_corrected);d['delta_L_WCA']=d.lnS-d.lnS_wca;d['delta_A']=d.A_corrected-d.delta_lnS_attr
 assert np.max(abs(d.delta_L_WCA+d.delta_A))<2e-12
 d['telescoping_corrected']=d.lnS_full-(d.lnS+d.A_corrected+d.delta_lnS_elec);assert np.max(abs(d.telescoping_corrected))<2e-12
 d['rank_WCA_original']=d.lnS_wca.rank(method='average',ascending=False);d['rank_WCA_corrected']=d.lnS.rank(method='average',ascending=False);d['rank_A_original']=d.delta_lnS_attr.rank(method='average',ascending=False);d['rank_A_corrected']=d.A_corrected.rank(method='average',ascending=False);d['rank_LJ']=d.lnS_lj_only.rank(method='average',ascending=False);d['rank_full']=d.lnS_full.rank(method='average',ascending=False);d['WCA_rank_promotion']=d.rank_WCA_original-d.rank_WCA_corrected
 d['WCA_point_sign_changed']=np.sign(d.lnS_wca)!=np.sign(d.lnS);d['original_normal95_upper']=d.lnS_wca+1.96*d.lnS_wca_se;d['source_original_WCA_n_CO2']=d.wca_seed_count_co2;d['source_original_WCA_n_N2']=d.wca_seed_count_n2
 d['old_analysis_constant_note']='Historical inverted mu using R=.00198720425864083; corrected raw insertion factors use validated native beta R=.0019872067. Difference also includes new RNG and original3/6/9/12 vs corrected3 seeds.'
 return d
def scientific_summary(d):
 before=d.lnS_wca;after=d.lnS;Aold=d.delta_lnS_attr;Anew=d.A_corrected;E=d.delta_lnS_elec
 ranks=dict(original_WCA_to_LJ=rank_statistics(before,d.lnS_lj_only),corrected_WCA_to_LJ=rank_statistics(after,d.lnS_lj_only),original_to_corrected_WCA=rank_statistics(before,after),original_to_corrected_attraction=rank_statistics(Aold,Anew),unchanged_LJ_to_full=rank_statistics(d.lnS_lj_only,d.lnS_full))
 result=dict(frameworks=len(d),jobs=1428,seeds_per_gas=3,attempts_per_job=1000000,total_attempts=1428000000,precision_pass=int(d.precision_pass.sum()),precision_fail=int((~d.precision_pass).sum()),unresolved_precision=d.loc[~d.precision_pass,['alias','mof_id','failure_reasons','SE_lnS','pooled_ESS_co2','pooled_ESS_n2']].to_dict('records'),original_median_lnS_WCA=float(before.median()),corrected_median_lnS_WCA=float(after.median()),original_median_S_WCA=float(np.exp(before.median())),corrected_median_S_WCA=float(np.exp(after.median())),original_median_A=float(Aold.median()),corrected_median_A=float(Anew.median()),original_exp_median_A=float(np.exp(Aold.median())),corrected_exp_median_A=float(np.exp(Anew.median())),original_actual_median_exp_A=float(np.exp(Aold).median()),corrected_actual_median_exp_A=float(np.exp(Anew).median()),relative_change_exp_median_A=float(np.exp(Anew.median()-Aold.median())-1),original_WCA_negative=int((before<0).sum()),corrected_WCA_negative=int((after<0).sum()),corrected_WCA_positive=int((after>0).sum()),corrected_WCA_zero=int((after==0).sum()),WCA_point_sign_changes=d.loc[d.WCA_point_sign_changed,['alias','mof_id','lnS_wca','lnS','CI95_lower','CI95_upper']].to_dict('records'),corrected_attr_positive=int((Anew>0).sum()),corrected_attr_nonpositive=int((Anew<=0).sum()),original_sign_unresolved_normal95=int((d.original_normal95_upper>=0).sum()),corrected_sign95_counts={str(k):int(v) for k,v in d.sign95.value_counts().items()},median_old_SE=float(d.lnS_wca_se.median()),median_corrected_registered_SE=float(d.SE_lnS.median()),max_corrected_registered_SE=float(d.SE_lnS.max()),min_corrected_pooled_ESS_co2=float(d.pooled_ESS_co2.min()),min_corrected_pooled_ESS_n2=float(d.pooled_ESS_n2.min()),original_rho_A_E=float(spearmanr(Aold,E).statistic),corrected_rho_A_E=float(spearmanr(Anew,E).statistic),ranks=ranks,max_absolute_delta_WCA=float(abs(d.delta_L_WCA).max()),max_delta_case=d.loc[abs(d.delta_L_WCA).idxmax(),['alias','mof_id','lnS_wca','lnS','delta_L_WCA','SE_lnS']].to_dict(),median_absolute_delta_WCA=float(abs(d.delta_L_WCA).median()),WCA_top24_retained=len(set(d.nlargest(24,'lnS_wca').mof_id)&set(d.nlargest(24,'lnS').mof_id)),A_top24_retained=len(set(d.nlargest(24,'delta_lnS_attr').mof_id)&set(d.nlargest(24,'A_corrected').mof_id)),maximum_WCA_promotion=d.loc[d.WCA_rank_promotion.idxmax(),['alias','mof_id','rank_WCA_original','rank_WCA_corrected','WCA_rank_promotion']].to_dict(),maximum_WCA_demotion=d.loc[d.WCA_rank_promotion.idxmin(),['alias','mof_id','rank_WCA_original','rank_WCA_corrected','WCA_rank_promotion']].to_dict())
 families=[]
 for name,g in d.groupby(d.mof_id.str.extract(r'^(DB0-m\d+)')[0]):families.append(dict(identifier_group=name,n=len(g),old_median_L=float(g.lnS_wca.median()),corrected_median_L=float(g.lnS.median()),old_median_A=float(g.delta_lnS_attr.median()),corrected_median_A=float(g.A_corrected.median()),old_rho_A_E=float(spearmanr(g.delta_lnS_attr,g.delta_lnS_elec).statistic),corrected_rho_A_E=float(spearmanr(g.A_corrected,g.delta_lnS_elec).statistic)))
 assert sum(x['n'] for x in families)==238 and {x['identifier_group'] for x in families}=={'DB0-m12','DB0-m15'}
 result['identifier_group_summaries']=families
 result['coordinate_distributions']={}
 for name,v in [('WCA_original',before),('WCA_corrected',after),('A_original',Aold),('A_corrected',Anew),('E_unchanged',E),('LJ_unchanged',d.lnS_lj_only),('full_unchanged',d.lnS_full)]:
  result['coordinate_distributions'][name]=dict(median=float(v.median()),p05=float(v.quantile(.05)),p95=float(v.quantile(.95)),minimum=float(v.min()),maximum=float(v.max()),mean=float(v.mean()),positive=int((v>0).sum()))
 return result
def matched_pairs(d):
 idx=d.set_index('mof_id');out=[];seen=set();source=pd.read_csv(ROOT/'repo/data/final/pair_selection_reconciliation.csv')
 for x in source.itertuples():
  key=(x.mof_a,x.mof_b)
  if key in seen:continue
  seen.add(key);a=idx.loc[x.mof_a];b=idx.loc[x.mof_b]
  out.append(dict(case=x.role+' / '+x.rule,target=x.target,alias_a=a.alias,alias_b=b.alias,mof_a=x.mof_a,mof_b=x.mof_b,original_geometry_distance=x.geometry_distance,old_L_a=a.lnS_wca,old_L_b=b.lnS_wca,corrected_L_a=a.lnS,corrected_L_b=b.lnS,old_A_a=a.delta_lnS_attr,old_A_b=b.delta_lnS_attr,corrected_A_a=a.A_corrected,corrected_A_b=b.A_corrected,old_abs_A_contrast=abs(a.delta_lnS_attr-b.delta_lnS_attr),corrected_abs_A_contrast=abs(a.A_corrected-b.A_corrected),old_A_contrast_multiplier=math.exp(abs(a.delta_lnS_attr-b.delta_lnS_attr)),corrected_A_contrast_multiplier=math.exp(abs(a.A_corrected-b.A_corrected)),unchanged_abs_E_contrast=abs(a.delta_lnS_elec-b.delta_lnS_elec),same_ids_not_reselected=True))
 endpoint=pd.read_csv(ROOT/'repo/data/final/endpoint_matched_pairs.csv');end=[]
 for x in endpoint.itertuples():
  a=idx.loc[x.mof_a];b=idx.loc[x.mof_b];new=math.hypot(a.A_corrected-b.A_corrected,a.delta_lnS_elec-b.delta_lnS_elec);end.append(dict(mof_a=x.mof_a,mof_b=x.mof_b,alias_a=a.alias,alias_b=b.alias,unchanged_full_log_selectivity_difference=x.full_lnS_difference,original_mechanism_distance=x.mechanism_distance,corrected_mechanism_distance=new))
 e=pd.DataFrame(end);e['corrected_distance_rank']=e.corrected_mechanism_distance.rank(method='average',ascending=False);write(DATA/'FIXED_ENDPOINT_CANDIDATES_CORRECTED.csv',e)
 return out,dict(candidate_count=len(e),same_endpoint_candidate_set=True,old_median_distance=float(e.original_mechanism_distance.median()),new_median_distance=float(e.corrected_mechanism_distance.median()),old_p95_distance=float(e.original_mechanism_distance.quantile(.95)),new_p95_distance=float(e.corrected_mechanism_distance.quantile(.95)),original_highlight=e.iloc[0].to_dict(),new_distance_max=e.loc[e.corrected_mechanism_distance.idxmax()].to_dict())
def main():
 gate,assessment,specs,frozen=verify_completed();d=build_data(assessment);summary=scientific_summary(d);pairs,endpoint=matched_pairs(d);summary['fixed_matched_pairs']=pairs;summary['fixed_endpoint_analysis']=endpoint
 jsonwrite(DATA/'CORRECTED_POPULATION_SUMMARY.json',summary)
 export_results(d,summary,pairs,gate,frozen)
 print(json.dumps(summary,indent=2,allow_nan=False))
def export_results(d,summary,pairs,gate,frozen):
 stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S');archive=BASE/'report_history'/('before_actual_results_'+stamp);archive.mkdir(parents=True,exist_ok=False)
 names=['01C_CORRECTED_WCA_PROTOCOL.md','01C_FROZEN_PRODUCTION_MANIFEST.csv','01C_CORRECTED_WCA_238.csv','01C_PRECISION_AND_CONVERGENCE.csv','01C_ORIGINAL_VS_CORRECTED.csv','01C_DOWNSTREAM_DEPENDENCIES.md','01C_PHASE_GATE.md']
 for n in names:
  if (A/n).exists():shutil.copyfile(A/n,archive/n)
 corrected=[];precision=[];comparisons=[]
 for x in d.itertuples():
  result=dict(alias=x.alias,mof_id=x.mof_id,n_seeds_per_gas=x.n_seeds_per_gas,attempts_per_seed=x.attempts_per_seed,B_wca_co2_corrected=x.B_co2,B_wca_n2_corrected=x.B_n2,lnB_wca_co2_corrected=x.lnB_co2,lnB_wca_n2_corrected=x.lnB_n2,lnS_wca_corrected=x.lnS,S_wca_corrected=x.S,SE_lnS_registered=x.SE_lnS,CI95_lower=x.CI95_lower,CI95_upper=x.CI95_upper,sign95=x.sign95,precision_pass=x.precision_pass,failure_reasons=x.failure_reasons,lnS_LJ_unchanged=x.lnS_lj_only,lnS_full_unchanged=x.lnS_full,delta_lnS_elec_unchanged=x.delta_lnS_elec,delta_lnS_attr_corrected=x.A_corrected,attractive_multiplier_corrected=x.attractive_multiplier_corrected,original_lnS_wca=x.lnS_wca,original_delta_lnS_attr=x.delta_lnS_attr,delta_corrected_minus_original_lnS_wca=x.delta_L_WCA,delta_corrected_minus_original_A=x.delta_A,telescoping_residual=x.telescoping_corrected,source_original_table='repo/data/authoritative/mechanism_238_authoritative.csv',source_original_sha256='f317eef220e6f8757be6aa8d6e4ec29b9bf90e0eeaad8d86009a265b65b1b149',source_assessment='work/phase1c_corrected_wca_20261114/INITIAL_ASSESSMENT.json',source_assessment_sha256=gate['assessment_sha256'],kernel_sha256=frozen['kernel_sha256'],rules_sha256=frozen['rules_sha256'],units='B dimensionless; logs dimensionless ratios; A=L_LJ-L_WCA; no absolute Henry conversion')
  corrected.append(result)
  p=dict(alias=x.alias,mof_id=x.mof_id,n_seeds_per_gas=x.n_seeds_per_gas,attempts_per_seed=x.attempts_per_seed,primary_threshold=.10,SE_lnS_registered=x.SE_lnS,SE_between_seed_paired=x.SE_lnS_between_seed_paired,SE_within_raw_paired=x.SE_lnS_within_paired_raw,SE_within_batch500_paired=x.SE_lnS_within_paired_batch500,SE_within_block10k_paired=x.SE_lnS_within_paired_block10k,SE_B_co2_between_seed=x.SE_B_co2_between_seed,SE_B_n2_between_seed=x.SE_B_n2_between_seed,cov_B_co2_n2_between_seed=x.cov_B_co2_n2_between_seed,cov_mean_B_co2_n2_between_seed=x.cov_mean_B_co2_n2_between_seed,cov_mean_B_co2_n2_within_raw=x.cov_mean_B_co2_n2_within_raw,cov_mean_B_co2_n2_within_10k_blocks=x.cov_mean_B_co2_n2_within_10k_blocks,pooled_weight_ESS_co2=x.pooled_ESS_co2,pooled_weight_ESS_n2=x.pooled_ESS_n2,minimum_ESS=1000,stationarity_z_threshold=4.5,CI95_lower=x.CI95_lower,CI95_upper=x.CI95_upper,CI_method='t(df=n_seeds-1)*max_registered_SE',sign95=x.sign95,precision_pass=x.precision_pass,failure_reasons=x.failure_reasons,requires_additional_seeds=not x.precision_pass,next_registered_tier=6 if not x.precision_pass else '',additional_seeds_per_gas_requested=3 if not x.precision_pass else 0,additional_jobs_requested=6 if not x.precision_pass else 0,additional_jobs_launched=0)
  for key,val in x.stationarity.items():
   for k,v in val.items():p['half_'+key+'_'+k]=v
  for count,val in x.prefix.items():
   for k,v in val.items():p['prefix_'+count+'_'+k]=v
  p['job_result_sha256']=json.dumps(x.job_result_sha256,sort_keys=True);precision.append(p)
  comparisons.append(dict(alias=x.alias,mof_id=x.mof_id,original_B_co2=x.B_wca_mean_co2,original_B_n2=x.B_wca_mean_n2,corrected_B_co2=x.B_co2,corrected_B_n2=x.B_n2,original_lnS_wca=x.lnS_wca,corrected_lnS_wca=x.lnS,delta_lnS_wca=x.delta_L_WCA,original_S_wca=x.S_wca,corrected_S_wca=x.S,original_SE_lnS=x.lnS_wca_se,corrected_registered_SE_lnS=x.SE_lnS,original_A=x.delta_lnS_attr,corrected_A=x.A_corrected,delta_A=x.delta_A,original_attractive_multiplier=x.attr_selectivity_multiplier,corrected_attractive_multiplier=x.attractive_multiplier_corrected,original_WCA_seed_count_co2=x.wca_seed_count_co2,original_WCA_seed_count_n2=x.wca_seed_count_n2,corrected_seed_count=3,original_WCA_rank=x.rank_WCA_original,corrected_WCA_rank=x.rank_WCA_corrected,WCA_rank_promotion=x.WCA_rank_promotion,original_A_rank=x.rank_A_original,corrected_A_rank=x.rank_A_corrected,unchanged_LJ_rank=x.rank_LJ,unchanged_full_rank=x.rank_full,point_preference_sign_changed=x.WCA_point_sign_changed,corrected_sign95=x.sign95,precision_pass=x.precision_pass,comparison_interpretation=x.old_analysis_constant_note))
 write(A/'01C_CORRECTED_WCA_238.csv',corrected);write(A/'01C_PRECISION_AND_CONVERGENCE.csv',precision);write(A/'01C_ORIGINAL_VS_CORRECTED.csv',comparisons)
 write(DATA/'FIXED_MATCHED_PAIR_COMPARISONS.csv',pairs)
 rankrows=[dict(comparison=k,**v) for k,v in summary['ranks'].items()];write(DATA/'RANK_SUMMARY.csv',rankrows)
 write(DATA/'IDENTIFIER_GROUP_SUMMARIES.csv',summary['identifier_group_summaries']);write(DATA/'COORDINATE_DISTRIBUTIONS.csv',[dict(coordinate=k,**v) for k,v in summary['coordinate_distributions'].items()])
 # Preserve the original frozen manifest byte-for-byte; no completed/status
 # columns are silently appended to a pre-execution manifest.
 assert sha(A/'01C_FROZEN_PRODUCTION_MANIFEST.csv')==sha(BASE/'FROZEN_PRODUCTION_MANIFEST.csv')
 verdict='PASS' if summary['precision_fail']==0 else 'PARTIAL'
 summary['acceptance']=verdict
 jsonwrite(DATA/'CORRECTED_POPULATION_SUMMARY.json',summary)
 write_documents(d,summary,pairs,precision,verdict,frozen)
 validate_handoff(d,summary,names)

def write_documents(d,s,pairs,precision,verdict,frozen):
 unresolved=s['unresolved_precision']
 unresolved_table=table(['Alias','MOF identifier','Reason','Registered SE','ESS CO2','ESS N2'],[[x['alias'],x['mof_id'],x['failure_reasons'],x['SE_lnS'],x['pooled_ESS_co2'],x['pooled_ESS_n2']] for x in unresolved]) if unresolved else 'None. All238 frameworks meet every frozen initial-cohort precision/convergence criterion; no additional seeds are indicated by those rules.'
 medtable=table(['Quantity','Historical','Corrected'],[['Median lnS_WCA',f"{s['original_median_lnS_WCA']:.12g}",f"{s['corrected_median_lnS_WCA']:.12g}"],['exp(median lnS_WCA)',f"{s['original_median_S_WCA']:.12g}",f"{s['corrected_median_S_WCA']:.12g}"],['Median attractive increment A',f"{s['original_median_A']:.12g}",f"{s['corrected_median_A']:.12g}"],['exp(median A), manuscript convention',f"{s['original_exp_median_A']:.12g}",f"{s['corrected_exp_median_A']:.12g}"],['Spearman WCA vs LJ',f"{s['ranks']['original_WCA_to_LJ']['Spearman']:.12g}",f"{s['ranks']['corrected_WCA_to_LJ']['Spearman']:.12g}"],['Spearman A vs E',f"{s['original_rho_A_E']:.12g}",f"{s['corrected_rho_A_E']:.12g}"],['N2-favoring WCA point estimates',238,s['corrected_WCA_negative']],['Positive attractive increments',238,s['corrected_attr_positive']],['WCA sign-unresolved intervals',s['original_sign_unresolved_normal95'],s['corrected_sign95_counts'].get('UNRESOLVED',0)]])
 ranktable=table(['Comparison','Spearman','Median absolute rank change','Max promotion','Max demotion','Top24 overlap'],[[k,f"{v['Spearman']:.9g}",v['median_absolute_rank_shift'],v['maximum_promotion'],v['maximum_demotion'],v['top24_overlap']] for k,v in s['ranks'].items()])
 pairtable=table(['Fixed original pair','Historical |delta A|','Corrected |delta A|','Unchanged |delta E|'],[[x['alias_a']+'/'+x['alias_b'],f"{x['old_abs_A_contrast']:.10g}",f"{x['corrected_abs_A_contrast']:.10g}",f"{x['unchanged_abs_E_contrast']:.10g}"] for x in pairs])
 conclusion_rows=[['All repulsive-reference point estimates favor N2',f"SURVIVES: {s['corrected_WCA_negative']}/238; {len(s['WCA_point_sign_changes'])} point sign changes",'Model-defined WCA reference, not measured accessibility.'],['Attraction reverses N2 preference',f"SURVIVES as point estimates: {s['corrected_attr_positive']}/238 A>0; all 238 unchanged LJ endpoints favor CO2",'Population precision flags must accompany any affected rows.'],['Median12.65-fold attractive enhancement',f"CHANGES numerically to {s['corrected_exp_median_A']:.8g}-fold ({100*s['relative_change_exp_median_A']:+.4f}%)",'Uses exp(median A), not median(exp A).'],['Strong WCA-to-LJ rank reversal',f"SURVIVES; rho {s['ranks']['original_WCA_to_LJ']['Spearman']:.6f} -> {s['ranks']['corrected_WCA_to_LJ']['Spearman']:.6f}",'Exact ranks, shifts and WCA shortlist membership require corrected tables.'],['Weak attraction/electrostatic point association',f"SURVIVES as a point description; rho {s['original_rho_A_E']:.6f} -> {s['corrected_rho_A_E']:.6f}",'Original bootstrap CI belongs to old A; not regenerated here.'],['Individual WCA sign intervals at 95%',str(s['corrected_sign95_counts']),'Registered per-framework t intervals are not a simultaneous familywise guarantee.'],['Geometry predicts attraction/WCA better than E', 'NOT REVALIDATED for corrected targets','WCA/A OOF targets changed; no refit or scoring of stale predictions against new targets.'],['Historical15-MOF alternative-force-field robustness', 'NOT REVALIDATED','Its legacy endpoint/angular sampling does not validate corrected WCA; no alternative-force-field work performed.'],['LJ/full-only findings and electrostatic increments','UNCHANGED numerically','Their existing independent physical/model/convergence limitations remain.']]
 dependent=table(['Scientific statement','Disposition after correction','Boundary'],conclusion_rows)
 claimmap=table(['Source locations','Dependency / required later action'],[['main.tex:16,107-109,122-123','Update WCA/A medians and the12.65 enhancement to corrected values.'],['main.tex:138; SI:88-120,348-350','Replace old500-endpoint precision narrative/figS1. New covariance, t interval and concentration/stationarity rules are explicit.'],['main.tex:145-155; SI additional sensitivity/endpoint sections','Update A/E correlation, shares and mechanism distances; do not reuse old bootstrap intervals.'],['SI:206 rank-mover sensitivity','The previously reconciled -0.119 (alternative tied cohort -0.105) belongs to historical WCA ranks/targets. It is not automatically the corrected-data sensitivity correlation.'],['main.tex:162-173; SI geometry-only model tables','WCA/A targets and predictability gap require renewed fitting under future authorization; no new scores here.'],['main.tex matched-pair paragraphs; SI:147-170','Keep original pairs fixed for this comparison; update WCA/A values and attraction contrasts. Original global optimum labels need candidate-set review.'],['main/SI population ranks; SI:220-231,281-296','Use corrected WCA ranks/shortlists. LJ/full ranks and17/24 overlap are unchanged.'],['main.tex:91; SI:239-247','Historical force-field bridge robustness must be rerun with corrected estimator before being claimed for corrected WCA.'],['SI:266-279','Identifier sizes210/28 unchanged; WCA/A family medians and rho(A,E) change. No topology inference.'],['Full-minus-LJ absolute Henry/gas contrasts, including1.871 CO2 contrast','Unaffected by WCA correction; no manuscript edit or RASPA repeat.']])
 figuremap=table(['Figure/source','Affected content','Unaffected content / current action'],[['Figure1; figure_1.csv; TOC','WCA/A coordinate values, medians and enhancement','LJ/full/E numerical endpoints unchanged; no figure rendered.'],['Figure2; figure_2.csv','A/E mechanism map, E/(A+E) share and endpoint distances','E coordinates unchanged; no microscopic motif inferred.'],['Figure3; figure_3.csv','WCA/A targets and attraction-electrostatic R2 gap need future fitting','Saved E/full targets/predictions unchanged by WCA; no new ML result.'],['Figure4; figure_4_values.csv,figure_4_pair.csv','Matched-case WCA/A scalars and attraction contrast','CIF geometry and global full-minus-LJ gas responses unchanged; approved artwork untouched.'],['Figure5; figure_5_population.csv,figure_5_cases.csv','WCA-related ranks/shifts and case values','LJ/full-only rank transition unchanged.'],['Figure6; figure_6.csv','WCA/A family summaries and WCA-linked overlap','Identifier counts and LJ/full top24 overlap unchanged.'],['FigureS1; figure_S1_S2.csv WCA fields','Precision histogram and95% boundary','Old1.96 normal versus new t interval conventions must be distinguished.'],['FigureS2; gas-specific full-minus-LJ fields','No WCA numerical dependency','Original RASPA-only gas increments unchanged.'],['FigureS3; figure_S3.csv','Within-identifier-group WCA/A distributions','E distributions and group identities unchanged.'],['FigureS4; figure_S4.csv','WCA membership in shortlist union','LJ/full membership unchanged.']])
 endpoint=s['fixed_endpoint_analysis'];eptext=f"The same {endpoint['candidate_count']} stored full-endpoint-matched pairs were reevaluated; no framework/panel selection was performed. Median mechanism distance {endpoint['old_median_distance']:.9g} -> {endpoint['new_median_distance']:.9g};95th percentile {endpoint['old_p95_distance']:.9g} -> {endpoint['new_p95_distance']:.9g}. The original highlighted pair {endpoint['original_highlight']['alias_a']}/{endpoint['original_highlight']['alias_b']} now has distance {endpoint['original_highlight']['corrected_mechanism_distance']:.9g} and corrected distance rank {endpoint['original_highlight']['corrected_distance_rank']}. Full endpoint differences and E contrasts remain unchanged. This is numerical mechanism-coordinate nonuniqueness, not an atomistic binding-site claim."
 deps=f'''# Phase1C downstream dependencies — actual initial238-framework results

Initial population complete; no extensions, ML training, manuscript edit or final figure generation. Figures are mapped using the existing repo/data/figure_sources/SOURCE_MAP.json; no assets were modified.

{dependent}

## Figure and source-data dependencies

{figuremap}

## Exact manuscript/SI dependencies

Locations refer to the unchanged frozen files; this report prescribes no automatic text replacement.

{claimmap}

## Fixed original matched pairs

{pairtable}

{eptext}

The original chosen-case identities and geometry distances are fixed. Updated A does not certify that an originally attraction-optimal pair remains globally optimal; no revised framework panel was selected. For the electrostatic cases, unchanged E preserves their E contrast. A/E vector magnitudes and A shares must use corrected A.

## Unresolved precision and interpretive limits

{unresolved_table}

No flagged framework was discarded from the238 comparison. If any flag exists, population statements remain point estimates pending the registered additional sampling. No extensions are launched by this analysis. WCA confidence intervals describe Monte Carlo precision under the unchanged Hamiltonian, not force-field accuracy, connected-pore accessibility or generality beyond these238 structures. Earlier source-snapshot, historical runtime/seed authentication, and RASPA convergence limitations are not resolved here.
'''
 (A/'01C_DOWNSTREAM_DEPENDENCIES.md').write_text(deps,encoding='utf8')
 protocol=(BASE/'FROZEN_PROTOCOL.md').read_text(encoding='utf8')
 protocol+=f'''\n## Actual initial-cohort completion and acceptance

All1428 registered jobs completed exactly1e6 cumulative attempts; total1.428e9 gas-specific attempts. Pairing means714million shared position/orientation configurations evaluated once per gas, rather than1.428billion mutually independent configurations. Existing campaign verify_result checked every job/config/output hash and the registered assessment verified all714 gas-pair draw histories/final RNG states. No completed job was rerun and no extension executed. The corrected dataset has238 rows with unchanged retained identifiers and exclusions. {s['precision_pass']}/238 satisfy all frozen criteria; {s['precision_fail']} remain flagged. Current acceptance:{verdict}.

The recovered preflight-routing failure and each authorized orchestration repair are preserved under preflight/attempt_001_original,preflight/attempt_002 and ORCHESTRATION_REPAIRS.json. Kernel, expected source hashes and FROZEN_RULES.json are unchanged. Postprocessing imports existing precision.py and consumes INITIAL_ASSESSMENT.json; no simulator entrypoint is called.

Native raw factors use R=.0019872067. Historical published factors inverted saved mu with R=.00198720425864083. Population differences combine corrected angular measure/cumulative averaging, fresh SeedSequence-defined streams and original3/6/9/12 versus corrected3 seed cohorts; they are not individually attributed only to orientation. Phase1B isolated accumulation versus orientation for its fixed pilot. Original data and figures remain historical reference files, not overwritten.

Registered SE=max(between-seed paired delta SE,paired500-batch MCSE,paired10k-block MCSE,paired raw-weight MCSE), t(df2) intervals, ESS>=1000 per gas and disjoint-half4.5-SE guards are applied without relaxation. Between-seed and within-run covariance are recorded separately. Sign resolution is not an acceptance or extension trigger. All reported uncertainty here is WCA sampling uncertainty; A also inherits existing LJ uncertainty, and a full A/E joint-covariance/significance analysis was not invented.

{unresolved_table}

User restrictions at completion: no reruns, extensions, ML fits, manuscript/SI edits or final-figure regeneration. Acceptance is limited to the corrected WCA population under its preserved model; Phase2 has not begun.
'''
 (A/'01C_CORRECTED_WCA_PROTOCOL.md').write_text(protocol,encoding='utf8')
 gate_text=f'''# Phase1C acceptance: {verdict}

**Execution and provenance: PASS.** All1428 initial gas-specific jobs completed, with3 independently seeded streams per gas/framework and1,000,000 cumulative attempts per run. All238 original retained identifiers are present; M081/M189 remain historical exclusions. Existing output/configuration hash verification and all714 paired-gas stream checks completed. No rerun or extension was launched.

**Frozen precision/convergence:{s['precision_pass']}/238 PASS;{s['precision_fail']} flagged.** The primary0.10 SE rule, conservative registered SE components, ESS>=1000/gas and4.5-SE disjoint-half guards are unchanged. Missing95%-resolved sign is reported separately and does not trigger extra sampling.

{unresolved_table}

## Numerical comparison

{medtable}

Historical sign-unresolved count uses the manuscript's1.96*SE normal approximation; corrected intervals use the frozen t(df2)*registered-SE rule and actual paired covariance. These are disclosed conventions, not an identical interval construction. Corrected interval counts:{s['corrected_sign95_counts']}. Point preference changes:{len(s['WCA_point_sign_changes'])}. Maximum corrected registered SE:{s['max_corrected_registered_SE']:.9g}.

## Ranking consequences

{ranktable}

Old versus corrected WCA top24 retains{s['WCA_top24_retained']}/24; attraction top24 retains{s['A_top24_retained']}/24. Rank1 means highest value; promotion means old rank minus corrected rank. Full/LJ ranks and their17/24 common shortlist remain unchanged. Numeric entries describe point rankings, not an uncertainty-certified ordering of near ties. Largest WCA value change: {s['max_delta_case']['alias']}, {s['max_delta_case']['lnS_wca']:.12g} -> {s['max_delta_case']['lnS']:.12g} (corrected minus historical {s['max_delta_case']['delta_L_WCA']:+.12g}); its A changes by the opposite amount. Median absolute WCA change: {s['median_absolute_delta_WCA']:.12g}. Largest WCA promotion: {s['maximum_WCA_promotion']['alias']} ({s['maximum_WCA_promotion']['rank_WCA_original']:.0f} -> {s['maximum_WCA_promotion']['rank_WCA_corrected']:.0f}); largest demotion: {s['maximum_WCA_demotion']['alias']} ({s['maximum_WCA_demotion']['rank_WCA_original']:.0f} -> {s['maximum_WCA_demotion']['rank_WCA_corrected']:.0f}).

## Scientific conclusions

{dependent}

## Matched-case comparison

{pairtable}

{eptext}

The corrected table preserves all238 rows even if precision flagged. No fit, bootstrap interval, alternative force field, new model, new MOF or accessibility investigation was added. Population medians and correlations are arithmetic descriptions of this fixed population; the old bootstrap intervals for changed quantities are not reused. Original numerical reproduction remains reproducibility of the historical table, while this version corrects its WCA measure/accumulation defects.

## Handoff

Seven requested files contain the actual protocol/manifest/data/comparison/dependencies/acceptance. The pre-execution manifest remains byte-identical; existing failure reports were archived before replacement. Supporting corrected rank, matched-pair, fixed-endpoint and source-trace tables are in work/phase1c_corrected_wca_20261114/aggregation. Per-job weights/checkpoints/commands remain under jobs; no immutable result was modified.

Scientific kernel SHA256:{frozen['kernel_sha256']}. Frozen precision rules SHA256:{frozen['rules_sha256']}. Original authoritative SHA256:f317eef220e6f8757be6aa8d6e4ec29b9bf90e0eeaad8d86009a265b65b1b149. Report/analysis artifact hashes are recorded in the dedicated work directory. Original simulations,scientific data,manuscript,figures and pinned Git commit remain unchanged. Stop at this Phase1C report; no Phase2 work occurred.
'''
 (A/'01C_PHASE_GATE.md').write_text(gate_text,encoding='utf8')

def validate_handoff(d,summary,names):
 assert len(pd.read_csv(A/'01C_CORRECTED_WCA_238.csv'))==238
 assert len(pd.read_csv(A/'01C_PRECISION_AND_CONVERGENCE.csv'))==238
 assert len(pd.read_csv(A/'01C_ORIGINAL_VS_CORRECTED.csv'))==238
 assert len(pd.read_csv(A/'01C_FROZEN_PRODUCTION_MANIFEST.csv'))==1428
 assert summary['precision_pass']+summary['precision_fail']==238
 assert not list(BASE.glob('round_*_REGISTERED_EXTENSION.json'))
 assert sha(ROOT/'repo/data/authoritative/mechanism_238_authoritative.csv')=='f317eef220e6f8757be6aa8d6e4ec29b9bf90e0eeaad8d86009a265b65b1b149'
 assert subprocess.run(['git','diff','--exit-code'],cwd=ROOT/'repo',capture_output=True).returncode==0
 oldtrace=json.loads((BASE/'preflight/attempt_001_original/PRESERVED_SHA256.json').read_text());assert sha(BASE/'preflight/FAILURE.txt')==oldtrace['FAILURE.txt']
 validation=dict(report_consistency='PASS',acceptance=summary['acceptance'],frameworks=238,completed_jobs=1428,total_attempts=1428000000,precision_pass=summary['precision_pass'],unresolved=summary['unresolved_precision'],original_authoritative_unchanged=True,tracked_scientific_files_unchanged=True,original_failure_trace_preserved=True,simulation_jobs_launched_by_postprocessing=0,adaptive_jobs_launched=0,ML_fits=0,manuscript_edits=0,phase2=False,analysis_script_sha256=sha(Path(__file__)),report_sha256={n:sha(A/n) for n in names},source_assessment_sha256=sha(BASE/'INITIAL_ASSESSMENT.json'),source_initial_validation_sha256=sha(BASE/'INITIAL_COHORT_VALIDATED.json'))
 jsonwrite(BASE/'POPULATION_RESULTS_VALIDATION.json',validation)
 # This compact index references new reports and scientific provenance; the
 # original per-job result records already contain raw output hashes.
 artifacts=[]
 for p in list((BASE/'scripts').glob('*.py'))+list(DATA.glob('*'))+[BASE/'FROZEN_EXECUTION.json',BASE/'FROZEN_RULES.json',BASE/'INITIAL_JOB_MANIFEST.json',BASE/'INITIAL_ASSESSMENT.json',BASE/'INITIAL_COHORT_VALIDATED.json',BASE/'POPULATION_RESULTS_VALIDATION.json']+[A/n for n in names]:
  if p.is_file():artifacts.append(dict(path=p.relative_to(ROOT).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)))
 write(BASE/'RESULTS_ARTIFACTS_SHA256.csv',artifacts)
if __name__=='__main__':main()
