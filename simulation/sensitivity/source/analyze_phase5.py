"""Fixed six-framework sensitivity analysis of saved Phase5 results only."""
import sys,json,csv,math,itertools,collections
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import t,rankdata,spearmanr
from models import BASE,ROOT,P4,source,sha,dump
sys.path.insert(0,str(P4))
from analyze import aggregate,original_rows,influence,write
OUT=ROOT/'repo/review';CFG=json.loads((BASE/'protocol.json').read_text());SEEDS=CFG['seed_labels'];T95=float(t.ppf(.975,2))
STATE={'wca':'00','lj_only':'10','full':'11'}

def read(p):return json.loads(Path(p).read_text())
def ci(v,se,n=1):
    h=float(t.ppf(1-.05/(2*n),2))*se;return v-h,v+h
def label(v,se):
    lo,hi=ci(v,se);return 'CO2_FAVORED' if lo>0 else 'N2_FAVORED' if hi<0 else 'UNRESOLVED'
def normalized(logw):return np.exp(logw-logsumexp(logw)+math.log(len(logw)))
def mcse(z):
    return float(z.std(ddof=1)/math.sqrt(len(z))),float(z.reshape(-1,10000).mean(axis=1).std(ddof=1)/math.sqrt(len(z)//10000))
def scalar(values,within):
    between=float(np.std(values,ddof=1)/math.sqrt(3));raw=float(np.linalg.norm([r[0] for r in within])/3);block=float(np.linalg.norm([r[1] for r in within])/3)
    return dict(value=float(np.mean(values)),SE=max(between,raw,block),SE_between=between,SE_raw=raw,SE_block10k=block)
def gas_summary(records,gas):
    v=np.array([r['gas'][gas]['logB'] for r in records]);se=max(float(v.std(ddof=1)/math.sqrt(3)),
        float(np.linalg.norm([r['gas'][gas]['SE_logB_raw'] for r in records])/3),float(np.linalg.norm([r['gas'][gas]['SE_logB_block10k'] for r in records])/3))
    return dict(value=float(v.mean()),SE=se,arithmetic_mean_B=float(np.mean(np.exp(v))))
def logs(folder,state,baseline=False):
    if state=='wca':return -np.asarray(np.load(folder/'wca_reduced.npy',mmap_mode='r'))
    a=np.load(folder/'native_reduced.npy',mmap_mode='r');n=200000 if state=='lj_only' else 1000000
    z=-np.asarray(a[:,:n,0]);return z if state=='lj_only' else z-np.asarray(a[:,:n,1])

def main():
    assert CFG['panel']==['M002','M029','M043','M085','M084','M171']
    assert CFG['arms']['charge']['status']=='BLOCKED' and CFG['arms']['guest']['status']=='COMPLETE'
    assert len(list((BASE/'traces/guest').glob('*/conditions/*.json')))==54
    norms={r['alias']:r for r in read(BASE/'henry_normalization.json')}
    states=[];changes=[];metrics={};contrasts={};gas_effects={};details={}
    for alias in CFG['panel']:
        folders=[BASE/'traces/guest'/f'{alias}_s{s}' for s in SEEDS]
        oldfolders=[P4/'traces'/f'{alias}_s{s}' for s in SEEDS]
        for folder in folders:
            final=read(folder/'native_result.json');assert final['status']=='COMPLETE'
            assert sha(folder/'native_reduced.npy')==final['native_reduced_sha256']
        factor=norms[alias]['factor_mol_kg_Pa_per_B'];logfactor=math.log(factor)
        new={state:[read(f/'conditions'/f'{state}.json') for f in folders] for state in STATE}
        old00=[read(f/'diagnostics.json')['corners']['00'] for f in oldfolders]
        originals={st:original_rows(alias,st) for st in ['lj_only','full']}
        for model in ['baseline','TraPPE']:
            metrics[model,alias]={};gas_effects[model,alias]={}
            for state in STATE:
                records=(new[state] if model=='TraPPE' else old00 if state=='wca' else None)
                if records is not None:
                    r=aggregate(records);value,se=r['L'],r['SE'];quality=r['precision_pass'];reason=r['unresolved']
                    gas={g:gas_summary(records,g) for g in ['CO2','N2']}
                    rec=dict(model=model,alias=alias,state=state,status='COMPLETE' if model=='TraPPE' else 'REUSED',
                        L=value,SE_L=se,SE_L_between=r['SE_between'],SE_L_raw=r['SE_within_raw'],SE_L_block10k=r['SE_within_block10k'],
                        precision_pass=quality,unresolved=reason,half_z=r['half_z'],n_seeds=3,attempts_per_gas_seed=1000000 if state!='lj_only' else 200000)
                    for g in gas:rec[g+'_pooled_ESS']=r['pooled_ESS'][g];rec[g+'_min_seed_ESS']=min(x['gas'][g]['ESS'] for x in records)
                else:
                    o=originals[state];value,se=o['L'],o['SE'];quality=not (state=='full' and alias in ['M085','M084'])
                    reason='Original full-CO2 tail/ESS limitation inherited from Phases2/4' if not quality else 'Native weight streams unavailable; original seed/native block SE retained'
                    rec=dict(model=model,alias=alias,state=state,status='REUSED_ORIGINAL_RASPA',L=value,SE_L=se,SE_L_between=o['SE_seed'],
                        SE_L_native_unknown_gas_cov_bound=o['SE_native_unknown_cov_bound'],precision_pass='',unresolved=reason,n_seeds=o['n'],original_cycles_per_seed=50000 if state=='full' else 10000)
                    gas={g:dict(value=o['gas'][g]['mean_logKH']-logfactor,SE=o['gas'][g]['SE'],
                        arithmetic_mean_B=float(np.mean([math.exp(r['logs'][gi])-0 for r in o['per_seed']]))/factor)
                        for gi,g in enumerate(['CO2','N2'])}
                rec['CI95_L_lower'],rec['CI95_L_upper']=ci(value,se);rec['family6_L_lower'],rec['family6_L_upper']=ci(value,se,6)
                rec['preference_sign95']=label(value,se)
                rec['sampling_qualified_preference']=label(value,se) if quality else 'UNRESOLVED_SAMPLING'
                rec['interpretation_limit']='M085 full-CO2 rare-tail convergence is not certified by a registered-precision pass or shared-pose agreement' if alias=='M085' and state=='full' else 'Finite-sample Monte Carlo precision; no experimental accuracy or unsampled-tail guarantee'
                rec['Henry_factor_mol_kg_Pa_per_B']=factor if state!='wca' else ''
                for g,v in gas.items():
                    rec[g+'_SE_mean_log']=v['SE']
                    if state=='wca':rec[g+'_geometric_B']=math.exp(v['value']);rec[g+'_mean_logB']=v['value']
                    else:
                        lo,hi=ci(v['value']+logfactor,v['SE']);rec[g+'_mean_logKH']=v['value']+logfactor
                        rec[g+'_geometric_KH_mol_kg_Pa']=math.exp(v['value']+logfactor)
                        rec[g+'_arithmetic_KH_mol_kg_Pa']=v['arithmetic_mean_B']*factor
                        rec[g+'_CI95_KH_lower']=math.exp(lo);rec[g+'_CI95_KH_upper']=math.exp(hi)
                rec['source']=';'.join(str((f/'conditions'/f'{state}.json').relative_to(ROOT)).replace('\\','/') for f in folders) if model=='TraPPE' else 'Phase4 saved correctedWCA; repo/data/provenance/raspa_final_gas_rows.csv'
                states.append(rec);metrics[model,alias][state]=dict(value=value,SE=se,quality=quality,reason=reason)
                gas_effects[model,alias][state]=gas
        # Paired changes use identical saved poses, explicitly separate from
        # differences against archived native endpoint estimates.
        for state in STATE:
            vals=[];within=[];gvals={g:[] for g in ['CO2','N2']};gwithin={g:[] for g in gvals};bc={g:[] for g in gvals}
            for f,old in zip(folders,oldfolders):
                newlog=logs(f,state);oldlog=logs(old,state,True);assert newlog.shape==oldlog.shape
                delta=(logsumexp(newlog,axis=1)-logsumexp(oldlog,axis=1))
                vals.append(float(delta[0]-delta[1]));within.append(mcse(influence(newlog)-influence(oldlog)))
                for gi,g in enumerate(gvals):
                    gvals[g].append(float(delta[gi]));gwithin[g].append(mcse(normalized(newlog[gi])-normalized(oldlog[gi])))
                    bc[g].append(float(math.exp(logsumexp(.5*(newlog[gi]+oldlog[gi]))-.5*(logsumexp(newlog[gi])+logsumexp(oldlog[gi])))))
            paired=scalar(vals,within);n=metrics['TraPPE',alias][state];o=metrics['baseline',alias][state]
            delta=n['value']-o['value'];bound=n['SE']+o['SE'];lo,hi=ci(delta,bound)
            row=dict(alias=alias,state=state,delta_L_vs_archived_baseline=delta,SE_archived_comparison_cov_bound=bound,CI95_archived_lower=lo,CI95_archived_upper=hi,
                paired_same_pose_delta_L=paired['value'],paired_same_pose_SE=paired['SE'],paired_same_pose_SE_between=paired['SE_between'],paired_same_pose_SE_raw=paired['SE_raw'],paired_same_pose_SE_block10k=paired['SE_block10k'],
                alternative_precision_pass=n['quality'],paired_comparison_sampling_qualified=n['quality'] and o['quality'],baseline_qualification=o['reason'])
            row['paired_CI95_lower'],row['paired_CI95_upper']=ci(paired['value'],paired['SE'])
            row['paired_family18_lower'],row['paired_family18_upper']=ci(paired['value'],paired['SE'],18)
            for g in gvals:
                gr=scalar(gvals[g],gwithin[g]);row[g+'_paired_delta_logB']=gr['value'];row[g+'_paired_SE_delta_logB']=gr['SE'];row[g+'_min_model_BC']=min(bc[g])
                gn=gas_effects['TraPPE',alias][state][g];go=gas_effects['baseline',alias][state][g]
                row[g+'_delta_logKH_or_logB_vs_archived']=gn['value']-go['value'];row[g+'_SE_archived_cov_bound']=gn['SE']+go['SE']
            changes.append(row)
        # Actual covariance for attractive/electrostatic increments with unequal
        # endpoint sample counts: pad the200k influence with its1m/200k weight.
        inc={k:[] for k in ['A','E','E_CO2','E_N2']};incwithin={k:[] for k in inc}
        for f in folders:
            w,j,full=[logs(f,s) for s in ['wca','lj_only','full']]
            L=[float(logsumexp(x[0])-logsumexp(x[1])) for x in [w,j,full]]
            pad=np.zeros(1000000);pad[:200000]=5*influence(j)
            for k,v,z in [('A',L[1]-L[0],pad-influence(w)),('E',L[2]-L[1],influence(full)-pad)]:
                inc[k].append(v);incwithin[k].append(mcse(z))
            for gi,g in enumerate(['CO2','N2']):
                v=float(logsumexp(full[gi])-math.log(1000000)-logsumexp(j[gi])+math.log(200000))
                z=normalized(full[gi])-1;z[:200000]-=5*(normalized(j[gi])-1)
                inc['E_'+g].append(v);incwithin['E_'+g].append(mcse(z))
        effects={k:scalar(inc[k],incwithin[k]) for k in inc}
        for k in ['A','E']:
            effects[k]['quality']=all(metrics['TraPPE',alias][s]['quality'] for s in (['wca','lj_only'] if k=='A' else ['lj_only','full']))
            metrics['TraPPE',alias][k]=effects[k]
        oldm=metrics['baseline',alias]
        for k,left,right in [('A','lj_only','wca'),('E','full','lj_only')]:
            oldm[k]=dict(value=oldm[left]['value']-oldm[right]['value'],SE=oldm[left]['SE']+oldm[right]['SE'],
                quality=oldm[left]['quality'] and oldm[right]['quality'],reason='Unknown original cross-state covariance: estimated SE sum bound')
        details[alias]=effects
    for a in CFG['panel']:states.append(dict(model='periodic_EQeq',alias=a,state='full',status='BLOCKED',
        unresolved=CFG['arms']['charge']['reason'],n_seeds=0,executed_jobs=0,blocked_jobs=3))
    # No bootstrap or invented covariance: conservative pairwise intervals and
    # conditional rank ranges within exactly the frozen six-case panel.
    ranks=[];rank_summary={}
    for state in ['wca','lj_only','full','E']:
        model_orders={}
        for model in ['baseline','TraPPE']:
            ordered=sorted(CFG['panel'],key=lambda a:(-metrics[model,a][state]['value'],a));model_orders[model]=ordered
            for a in CFG['panel']:
                r=metrics[model,a][state];higher=[];lower=[];resolved=0
                for b in CFG['panel']:
                    if b==a:continue
                    q=metrics[model,b][state];lo,hi=ci(r['value']-q['value'],r['SE']+q['SE'],15)
                    if hi<0:higher.append(b)
                    if lo>0:lower.append(b)
                    if (hi<0 or lo>0) and r['quality'] and q['quality']:resolved+=1
                ranks.append(dict(model=model,alias=a,target=state,panel_size=6,point_rank=ordered.index(a)+1,
                    point_value=r['value'],SE=r['SE'],family15_conditional_best_rank=1+len(higher),family15_conditional_worst_rank=6-len(lower),
                    resolved_pair_relations_without_flagged_sampling_limits=resolved,no_flagged_sampling_limit=r['quality'],
                    caution='Intervals use estimated SE sum bound and t(df2); conditional ranges do not certify heavy-tail convergence or population ranks'))
        ob=model_orders['baseline'];ot=model_orders['TraPPE'];rho=float(spearmanr([ob.index(a) for a in CFG['panel']],[ot.index(a) for a in CFG['panel']]).statistic)
        rank_summary[state]=dict(baseline_order=ob,alternative_order=ot,point_spearman_rho=rho)
    # Predefined M085-minus-M029 contrasts; never select another pair.
    pair=[]
    for model in ['baseline','TraPPE']:
        for quantity in ['A','E']:
            a,b=metrics[model,'M085'][quantity],metrics[model,'M029'][quantity];delta=a['value']-b['value'];se=a['SE']+b['SE'];lo,hi=ci(delta,se)
            row=dict(model=model,contrast='M085_MINUS_M029',quantity=quantity,value=delta,SE_unknown_between_framework_cov_bound=se,
                CI95_lower=lo,CI95_upper=hi,precision_qualified=a['quality'] and b['quality'],enhancement_factor_ratio=math.exp(delta))
            row['family2_lower'],row['family2_upper']=ci(delta,se,2)
            if quantity=='E':
                for g in ['CO2','N2']:
                    if model=='TraPPE':ga,gb=details['M085']['E_'+g],details['M029']['E_'+g]
                    else:
                        def oldgas(a):
                            f,j=gas_effects[model,a]['full'][g],gas_effects[model,a]['lj_only'][g]
                            return dict(value=f['value']-j['value'],SE=f['SE']+j['SE'])
                        ga,gb=oldgas('M085'),oldgas('M029')
                    row[g+'_contrast']=ga['value']-gb['value'];row[g+'_SE_cov_bound']=ga['SE']+gb['SE']
            pair.append(row)
    increments=[]
    for a in CFG['panel']:
        for model in ['baseline','TraPPE']:
            d=metrics[model,a];row=dict(alias=a,model=model,
                uncertainty='Measured seed/raw/block covariance' if model=='TraPPE' else 'Estimated sum-of-state-SE bound; historical cross-state covariance unavailable')
            for k in ['A','E']:
                r=d[k];row[k]=r['value'];row[k+'_SE']=r['SE'];row[k+'_sampling_qualified']=r['quality']
                row[k+'_CI95_lower'],row[k+'_CI95_upper']=ci(r['value'],r['SE'])
                row[k+'_family6_lower'],row[k+'_family6_upper']=ci(r['value'],r['SE'],6)
                if model=='TraPPE':
                    for q in ['SE_between','SE_raw','SE_block10k']:row[k+'_'+q]=r[q]
            for g in ['CO2','N2']:
                full=gas_effects[model,a]['full'][g];lj=gas_effects[model,a]['lj_only'][g]
                row[g+'_E']=full['value']-lj['value']
                row[g+'_E_SE']=details[a]['E_'+g]['SE'] if model=='TraPPE' else full['SE']+lj['SE']
            if model=='TraPPE':
                change={r['state']:r for r in changes if r['alias']==a}
                for k,left,right in [('A','lj_only','wca'),('E','full','lj_only')]:
                    old=metrics['baseline',a][k]
                    row[k+'_delta_vs_archived']=d[k]['value']-old['value']
                    row[k+'_delta_SE_cov_bound']=d[k]['SE']+old['SE']
                    row[k+'_delta_CI95_lower'],row[k+'_delta_CI95_upper']=ci(row[k+'_delta_vs_archived'],row[k+'_delta_SE_cov_bound'])
                    dl,dr=change[left],change[right]
                    value=dl['paired_same_pose_delta_L']-dr['paired_same_pose_delta_L']
                    se=dl['paired_same_pose_SE']+dr['paired_same_pose_SE']
                    row[k+'_paired_model_delta']=value;row[k+'_paired_model_delta_SE_cov_bound']=se
                    row[k+'_paired_model_delta_CI95_lower'],row[k+'_paired_model_delta_CI95_upper']=ci(value,se)
                    row[k+'_paired_model_delta_family12_lower'],row[k+'_paired_model_delta_family12_upper']=ci(value,se,12)
            increments.append(row)
    si=[]
    for a in CFG['panel']:
        for model in ['baseline','TraPPE']:
            d=metrics[model,a];rank=next(r['point_rank'] for r in ranks if r['model']==model and r['alias']==a and r['target']=='full')
            row=dict(MOF=a,model=model)
            for state in ['wca','lj_only','full','A','E']:row[state+'_lnS_or_increment_SE']=f"{d[state]['value']:.4f} ({d[state]['SE']:.4f})"
            row['full_point_rank_of_six']=rank;row['qualification']='Unresolved sampling' if not all(d[s]['quality'] for s in STATE) else 'Conditional finite-sample estimate'
            if a=='M085' and model=='TraPPE':row['qualification']='Registered checks pass; full-CO2 tail caution'
            si.append(row)
    write(OUT/'05_STATE_RESULTS.csv',states);write(OUT/'05_MODEL_CHANGES.csv',changes);write(OUT/'05_PANEL_RANKINGS.csv',ranks)
    write(OUT/'05_M029_M085_CONTRASTS.csv',pair);write(OUT/'05_SI_COMPARISON.csv',si)
    write(OUT/'05_INCREMENT_RESULTS.csv',increments)
    dump(BASE/'analysis_summary.json',dict(rank_summary=rank_summary,metrics={f'{m}_{a}':r for (m,a),r in metrics.items()},
        paired_increment_diagnostics=details,matched_contrasts=pair,
        executable_jobs=54,completed_jobs=54,blocked_charge_jobs=18,
        new_state_sampling_failures=[dict(alias=r['alias'],state=r['state'],reason=r['unresolved']) for r in states if r['model']=='TraPPE' and not r['precision_pass']],
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'repo/review/01C_CORRECTED_WCA_238.csv',ROOT/'repo/data/authoritative/mechanism_238_authoritative.csv',BASE/'models.py',Path(__file__)]}))
    print(json.dumps(dict(rank_summary=rank_summary,matched_contrasts=pair,new_state_sampling_failures=[(r['alias'],r['state'],r['unresolved']) for r in states if r['model']=='TraPPE' and not r['precision_pass']]),indent=2))

if __name__=='__main__':main()
