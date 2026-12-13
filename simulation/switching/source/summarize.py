"""Phase 4 scientific summary from completed saved records only; never launches jobs."""
from pathlib import Path
import csv,json,math
import numpy as np
from scipy.stats import t
from analyze import BASE,ROOT,aggregate,original_rows,write,dump,sha

OUT=ROOT/'repo/review'
C=json.loads((BASE/'protocol.json').read_text())
SEEDS=C['seed_labels']
TP=float(t.ppf(.975,2));TF=float(t.ppf(1-.05/(2*8),2))

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def rel(p):return str(Path(p).relative_to(ROOT)).replace('\\','/')
def interval(value,se,prefix,family=8):
    return {prefix+'CI95_lower':value-TP*se,prefix+'CI95_upper':value+TP*se,
            prefix+'family95_lower':value-float(t.ppf(1-.05/(2*family),2))*se,
            prefix+'family95_upper':value+float(t.ppf(1-.05/(2*family),2))*se}
def sign(lo,hi):return 'POSITIVE' if lo>0 else 'NEGATIVE' if hi<0 else 'UNRESOLVED'
def contrast(ds,key):
    records=[d['corners'][key] for d in ds];vals=np.array([r['value'] for r in records])
    ss=float(vals.std(ddof=1)/math.sqrt(3))
    sr=float(np.linalg.norm([r['SE_raw'] for r in records])/3)
    sb=float(np.linalg.norm([r['SE_block10k'] for r in records])/3)
    return dict(value=float(vals.mean()),SE=max(ss,sr,sb),SE_between=ss,SE_raw=sr,SE_block10k=sb)

def seed_record(a,s,label,r,source,origin):
    z=dict(alias=a,seed_label=s,state_or_condition=label,origin=origin,
           L=r['L'],SE_L_raw=r['SE_L_raw'],SE_L_block10k=r['SE_L_block10k'],
           half_L_first=r['half_L'][0],half_L_second=r['half_L'][1],
           half_difference=r['half_difference'],half_SE=r['half_SE'],source=rel(source),
           observable='dimensionless insertion factor B; no absolute Henry conversion',
           actual_stream=f'PCG64 SeedSequence([20261114,{int(a[1:])},{s}]); shared gas/state configurations')
    for gas,g in r['gas'].items():
        for k in ['n','logB','ESS','max_weight_fraction','SE_logB_raw','SE_logB_block10k']:
            z[gas+'_'+k]=g[k]
    for n,v in r['prefix_L'].items():z['prefix_L_'+n]=v
    return z

def compact(r):
    keys=['L','n_seeds','SE','SE_between','SE_within_raw','SE_within_block10k','SE_within_native_unknown_gas_cov_bound',
          'CI95_lower','CI95_upper','family95_lower','family95_upper',
          'half_difference','half_z','precision_pass','unresolved']
    z={k:r.get(k,'') for k in keys}
    for g in ['CO2','N2']:z[g+'_pooled_ESS']=r.get('pooled_ESS',{}).get(g,'')
    return z

def main():
    assert C['panel']==['M002','M029','M043','M085','M089','M192','M084','M171']
    assert read(BASE/'progress.json')['completed']==192
    assert read(BASE/'control/endpoint_gate.json')['status']=='PASS'
    with (ROOT/'repo/review/01C_CORRECTED_WCA_238.csv').open(encoding='utf-8-sig') as f:
        corrected={r['alias']:r for r in csv.DictReader(f)}
    with (ROOT/'repo/data/provenance/raspa_final_gas_rows.csv').open(encoding='utf-8-sig') as f:
        native_rows=list(csv.DictReader(f))
    curves=[];crossings=[];cycles=[];seed_rows=[];overlaps=[];summary={};seen=set()
    for a in C['panel']:
        folders=[BASE/'traces'/f'{a}_s{s}' for s in SEEDS]
        ds=[read(f/'diagnostics.json') for f in folders]
        for s,f,d in zip(SEEDS,folders,ds):
            assert read(f/'native_result.json')['status']=='COMPLETE'
            assert read(f/'prepared.json')['preserved_configuration_hashes_verified']
            assert d['alias']==a and d['seed']==s
            for code in ['00','10','01','11']:
                seed_rows.append(seed_record(a,s,code,d['corners'][code],f/'diagnostics.json',
                    'NEW_AUTHORIZED_01' if code=='01' else 'REUSED_CONFIG_CORNER_CROSS_SCORE'))
            for o in d['overlaps']:
                assert 0<=o['BC']<=1+1e-10
                overlaps.append(dict(**o,source=rel(f/'diagnostics.json'),
                    interpretation='Bhattacharyya coefficient of normalized insertion weights on common uniform poses; not connectivity or a reweighting guarantee'))
            actual={p.stem for p in (f/'conditions').glob('*.json')}
            assert actual==set(C['new_conditions']),(a,s,actual)
            for name in sorted(actual):
                r=read(f/'conditions'/f'{name}.json');assert r['status']=='COMPLETE'
                assert r['alias']==a and r['seed']==s and math.isfinite(r['L'])
                assert r['attempts_per_gas']==(1000000 if name=='01' else 200000)
                if name=='01':assert abs(r['L']-d['corners']['01']['L'])<1e-12
                seen.add((a,s,name))
                if name!='01':seed_rows.append(seed_record(a,s,name,r,f/'conditions'/f'{name}.json','NEW_AUTHORIZED_INTERIOR_LAMBDA'))
        corner={code:aggregate([d['corners'][code] for d in ds]) for code in ['00','10','01','11']}
        old={code:original_rows(a,mode) for code,mode in [('10','lj_only'),('11','full')]}
        assert abs(old['10']['L']-float(corrected[a]['lnS_LJ_unchanged']))<1e-11
        assert abs(old['11']['L']-float(corrected[a]['lnS_full_unchanged']))<1e-11
        mid=corrected[a]['mof_id']
        for code,mode in [('10','lj_only'),('11','full')]:
            for r in old[code]['per_seed']:
                z=dict(alias=a,seed_label=r['seed'],state_or_condition=code,origin='REUSED_ORIGINAL_RASPA',
                       L=r['L'],observable='KH in mol kg^-1 Pa^-1; natural log ratio',
                       source='repo/data/provenance/raspa_final_gas_rows.csv',
                       actual_stream='Original RASPA production stream; numeric label does not identify PCG64 stream')
                for gi,g in enumerate(['CO2','N2']):
                    z[g+'_mean_logKH']=r['logs'][gi];z[g+'_native_logSE_delta']=r['native_sigma'][gi]
                seed_rows.append(z)
        path=[]
        for lam in C['lambda_grid']:
            if lam==0:
                r=corner['00'];source=';'.join(rel(f/'diagnostics.json') for f in folders)
                origin='REUSED_CORRECTED_WCA_MEAN_SEED_LOG_RATIO';records=[d['corners']['00'] for d in ds]
            elif lam==1:
                q=old['10'];se=q['SE'];r=dict(L=q['L'],n_seeds=q['n'],SE=se,
                    SE_between=q['SE_seed'],SE_within_native_unknown_gas_cov_bound=q['SE_native_unknown_cov_bound'],
                    precision_pass='',unresolved='Original endpoint insertion-weight streams unavailable; see common-pose corner10 diagnostics',
                    **interval(q['L'],se,'',72))
                source='repo/data/provenance/raspa_final_gas_rows.csv';origin='REUSED_ORIGINAL_LJ_HENRY';records=[]
            else:
                name=f'lambda_{round(lam*100):03d}'
                records=[read(f/'conditions'/f'{name}.json') for f in folders];r=aggregate(records)
                source=';'.join(rel(f/'conditions'/f'{name}.json') for f in folders);origin='NEW_INTERIOR_LAMBDA'
            z=dict(alias=a,lambda_value=lam,**compact(r),origin=origin,source=source,
                attempts_per_gas_per_seed=(1000000 if lam==0 else 200000 if lam!=1 else ''),
                original_native_cycles_per_seed=(10000 if lam==1 else ''))
            for g in ['CO2','N2']:
                if records:
                    z[g+'_mean_seed_logB']=float(np.mean([rr['gas'][g]['logB'] for rr in records]))
                    z[g+'_min_seed_ESS']=min(rr['gas'][g]['ESS'] for rr in records)
                    z[g+'_max_single_pose_weight_fraction']=max(rr['gas'][g]['max_weight_fraction'] for rr in records)
                else:z[g+'_mean_seed_logKH']=old['10']['gas'][g]['mean_logKH']
            z['point95_sign']=sign(z['CI95_lower'],z['CI95_upper'])
            z['family72_sign']=sign(z['family95_lower'],z['family95_upper'])
            path.append(z);curves.append(z)
        cr=dict(alias=a,point95_adjacent_brackets='',family72_adjacent_brackets='',
                family72_wider_sign_bounds='',interpretation='Tested-grid sign brackets only; no interpolated, unique or minimum threshold is established')
        for prefix,key in [('CI95','point95_adjacent_brackets'),('family95','family72_adjacent_brackets')]:
            found=[]
            for left,right in zip(path[:-1],path[1:]):
                if left[prefix+'_upper']<0 and right[prefix+'_lower']>0:
                    found.append(f"{left['lambda_value']:.2f}:{right['lambda_value']:.2f}")
            cr[key]=';'.join(found) or 'UNRESOLVED_AT_ADJACENT_NODES'
        neg=[r for r in path if r['family95_upper']<0];pos=[r for r in path if r['family95_lower']>0]
        pairs=[(p['lambda_value']-n['lambda_value'],n['lambda_value'],p['lambda_value']) for n in neg for p in pos if n['lambda_value']<p['lambda_value']]
        if pairs:
            _,lo,hi=min(pairs);cr['family72_wider_sign_bounds']=f'{lo:.2f}:{hi:.2f}'
        cr['all_nine_point_estimates_increasing']=all(r['L']>l['L'] for l,r in zip(path[:-1],path[1:]))
        crossings.append(cr)
        rev=contrast(ds,'reverse');ic=contrast(ds,'I_common')
        L0,L1,L01,L11=corner['00']['L'],old['10']['L'],corner['01']['L'],old['11']['L']
        I=L11-L1-rev['value'];sq=math.sqrt(old['11']['SE']**2+old['10']['SE']**2+rev['SE']**2)
        sb=old['11']['SE']+old['10']['SE']+rev['SE']
        row=dict(alias=a,L00=L0,L10=L1,L01=L01,L11=L11,n_seeds_00=3,n_seeds_01=3,
                 n_seeds_10=old['10']['n'],n_seeds_11=old['11']['n'],
                 L00_frozen_pooled_factor_estimator=float(corrected[a]['lnS_wca_corrected']),
                 L00_mean_log_minus_frozen_pooled=L0-float(corrected[a]['lnS_wca_corrected']),
                 A_no_charges=L1-L0,A_with_charges=L11-L01,E_after_LJ=L11-L1,E_before_LJ=rev['value'],
                 E_before_LJ_SE=rev['SE'],E_before_LJ_SE_between=rev['SE_between'],
                 E_before_LJ_SE_raw=rev['SE_raw'],E_before_LJ_SE_block10k=rev['SE_block10k'],
                 I_reference=I,I_SE_independence_approx=sq,I_SE_unknown_cross_state_cov_bound=sb,
                 I_common_pose=ic['value'],I_common_SE=ic['SE'],I_common_SE_between=ic['SE_between'],
                 I_common_SE_raw=ic['SE_raw'],I_common_SE_block10k=ic['SE_block10k'],
                 reverse_precision_pass=corner['01']['precision_pass'],reverse_unresolved=corner['01']['unresolved'],
                 full_cross_score_precision_pass=corner['11']['precision_pass'],full_cross_score_unresolved=corner['11']['unresolved'],
                 full_reference_SE=old['11']['SE'],LJ_reference_SE=old['10']['SE'],
                 full_cross_score_L=corner['11']['L'],LJ_cross_score_L=corner['10']['L'],
                 full_cross_score_minus_original=corner['11']['L']-L11,
                 LJ_cross_score_minus_original=corner['10']['L']-L1,
                 sources='repo/data/provenance/raspa_final_gas_rows.csv;'+ ';'.join(rel(f/'diagnostics.json') for f in folders))
        row.update(interval(rev['value'],rev['SE'],'E_before_LJ_'))
        row.update(interval(I,sq,'I_independence_'))
        row.update(interval(I,sb,'I_cov_bound_'))
        row.update(interval(ic['value'],ic['SE'],'I_common_'))
        for name,v,se in [('E_after_LJ',L11-L1,old['11']['SE']+old['10']['SE']),
                          ('A_no_charges',L1-L0,old['10']['SE']+corner['00']['SE']),
                          ('A_with_charges',L11-L01,old['11']['SE']+corner['01']['SE'])]:
            row[name+'_SE_cov_bound']=se;row.update(interval(v,se,name+'_'))
        for g in ['CO2','N2']:
            row[g+'_E_before_LJ_mean_logB']=float(np.mean([d['corners']['01']['gas'][g]['logB']-d['corners']['00']['gas'][g]['logB'] for d in ds]))
            row[g+'_reverse_pooled_ESS']=corner['01']['pooled_ESS'][g]
            row[g+'_full_cross_score_pooled_ESS']=corner['11']['pooled_ESS'][g]
            row[g+'_full_cross_score_min_seed_ESS']=min(d['corners']['11']['gas'][g]['ESS'] for d in ds)
            row[g+'_full_cross_score_max_pose_fraction']=max(d['corners']['11']['gas'][g]['max_weight_fraction'] for d in ds)
            rr=[r for r in native_rows if r['mof_id']==mid and r['mode']=='full' and r['gas']==g]
            row[g+'_original_full_max_native_relative_halfwidth']=max(float(r['native_unc_mol_kg_Pa'])/float(r['kh_mol_kg_Pa']) for r in rr)
        row['I_point95_sign']=sign(row['I_cov_bound_CI95_lower'],row['I_cov_bound_CI95_upper'])
        row['I_family8_sign']=sign(row['I_cov_bound_family95_lower'],row['I_cov_bound_family95_upper'])
        row['I_common_family8_sign']=sign(row['I_common_family95_lower'],row['I_common_family95_upper'])
        row['full_reliability_qualification']=('FULL_CO2_CROSS_SCORE_POOLED_ESS_FAIL' if a=='M084' else
            'FULL_CO2_RARE_TAIL_UNRESOLVED_SEE_PHASE2' if a=='M085' else 'Finite-sample evidence; unsampled tails not excluded')
        cycles.append(row)
        summary[a]=dict(corners={k:compact(v) for k,v in corner.items()},reverse=rev,I_common=ic,
                        curve_monotone_points=cr['all_nine_point_estimates_increasing'])
    assert len(seen)==192 and len(curves)==72 and len(overlaps)==480 and len(seed_rows)==312
    write(OUT/'04_ATTRACTION_SWITCHING.csv',curves)
    write(OUT/'04_CROSSINGS.csv',crossings)
    write(OUT/'04_INTERACTION_NONADDITIVITY.csv',cycles)
    write(OUT/'04_SEED_RESULTS.csv',seed_rows)
    write(OUT/'04_WEIGHT_OVERLAP.csv',overlaps)
    dump(BASE/'analysis_summary.json',dict(frameworks=summary,counts=dict(conditions=len(seen),traces=24,curve_points=len(curves),
         seed_rows=len(seed_rows),overlaps=len(overlaps)),t95_df2=TP,t_family8_df2=TF,
         source_hashes={p:sha(ROOT/p) for p in ['repo/data/authoritative/mechanism_238_authoritative.csv',
          'repo/review/01C_CORRECTED_WCA_238.csv','repo/data/provenance/raspa_final_gas_rows.csv',
          'work/phase4_interaction_switching_20261114/protocol.json','work/phase4_interaction_switching_20261114/analyze.py',
          'work/phase4_interaction_switching_20261114/summarize.py']}))
    print(json.dumps(dict(curve_points=len(curves),conditions=len(seen),seed_rows=len(seed_rows),overlaps=len(overlaps),
        new_precision_failures=[(a,n) for a in C['panel'] for n in C['new_conditions']
          if not aggregate([read(BASE/'traces'/f'{a}_s{s}'/'conditions'/f'{n}.json') for s in SEEDS])['precision_pass']],
        crossings=crossings),indent=2))

if __name__=='__main__':main()
