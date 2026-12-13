"""Direct-uniform integration, covariance and bounded Phase4 endpoint gate."""
from pathlib import Path
import json,math,re,csv
import numpy as np
from scipy.special import logsumexp
from scipy.stats import t
from backend import ROOT,BASE,sha
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf8')
def write(p,rows):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def gas_stats(logw):
    n=len(logw);ls=float(logsumexp(logw));ls2=float(logsumexp(2*logw));m=float(np.max(logw))
    scaled=np.exp(logw-m);v=scaled/scaled.mean();nb=n//10000
    return dict(n=n,logB=ls-math.log(n),log_sum_w=ls,log_sum_w2=ls2,max_log_w=m,
        ESS=float(math.exp(2*ls-ls2)),max_weight_fraction=float(math.exp(m-ls)),
        SE_logB_raw=float(v.std(ddof=1)/math.sqrt(n)),SE_logB_block10k=float(v.reshape(nb,10000).mean(axis=1).std(ddof=1)/math.sqrt(nb)))
def influence(logw):
    x=np.exp(logw-logsumexp(logw,axis=1)[:,None]+math.log(logw.shape[1]))
    return x[0]-x[1]
def single(logw):
    n=logw.shape[1];g=[gas_stats(v) for v in logw];z=influence(logw);blocks=z.reshape(-1,10000).mean(axis=1)
    half=[]
    for part in np.split(logw,2,axis=1):
        h=influence(part);hb=h.reshape(-1,10000).mean(axis=1)
        half.append(dict(L=float(logsumexp(part[0])-logsumexp(part[1])),SE=float(hb.std(ddof=1)/math.sqrt(len(hb)))))
    shift=half[1]['L']-half[0]['L'];s=math.hypot(half[0]['SE'],half[1]['SE'])
    return dict(gas=dict(zip(['CO2','N2'],g)),L=g[0]['logB']-g[1]['logB'],
        SE_L_raw=float(z.std(ddof=1)/math.sqrt(n)),SE_L_block10k=float(blocks.std(ddof=1)/math.sqrt(len(blocks))),
        half_L=[h['L'] for h in half],half_difference=shift,half_SE=s,
        prefix_L={str(k):float(logsumexp(logw[0,:k])-logsumexp(logw[1,:k])) for k in [n//4,n//2,3*n//4,n]})
def trace_arrays(alias,seed):
    folder=BASE/'traces'/f'{alias}_s{seed}';r=json.loads((folder/'native_result.json').read_text())
    assert r['status']=='COMPLETE'
    assert sha(folder/'native_reduced.npy')==r['native_reduced_sha256']
    return folder,np.load(folder/'wca_reduced.npy',mmap_mode='r'),np.load(folder/'native_reduced.npy',mmap_mode='r')
def original_rows(alias,mode):
    with (ROOT/'repo/data/provenance/framework_aliases.csv').open(encoding='utf-8-sig') as f:mid=next(r['mof_id'] for r in csv.DictReader(f) if r['alias']==alias)
    with (ROOT/'repo/data/provenance/raspa_final_gas_rows.csv').open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['mof_id']==mid and r['mode']==mode]
    jobs={}
    for r in rows:jobs.setdefault(r['job_id'],{})[r['gas']]=r
    pairs=[]
    for jid,g in jobs.items():
        assert set(g)=={'CO2','N2'}
        logs=[math.log(float(g[k]['kh_mol_kg_Pa'])) for k in ['CO2','N2']]
        sigma=[float(g[k]['native_unc_mol_kg_Pa'])/(2.776*float(g[k]['kh_mol_kg_Pa'])) for k in ['CO2','N2']]
        pairs.append(dict(L=logs[0]-logs[1],logs=logs,native_sigma=sigma,seed=int(g['CO2']['seed'])))
    n=len(pairs);vals=np.array([r['L'] for r in pairs]);se=float(vals.std(ddof=1)/math.sqrt(n));block=float(np.linalg.norm([sum(r['native_sigma']) for r in pairs])/n)
    gas={}
    for gi,k in enumerate(['CO2','N2']):
        v=np.array([r['logs'][gi] for r in pairs]);ss=float(v.std(ddof=1)/math.sqrt(n));sb=float(np.linalg.norm([r['native_sigma'][gi] for r in pairs])/n)
        gas[k]=dict(mean_logKH=float(v.mean()),SE=max(ss,sb),n=n,SE_seed=ss,SE_native=sb)
    return dict(L=float(vals.mean()),n=n,SE=max(se,block),SE_seed=se,SE_native_unknown_cov_bound=block,gas=gas,per_seed=pairs)
def aggregate(seeds):
    n=len(seeds);v=np.array([r['L'] for r in seeds]);se_seed=float(v.std(ddof=1)/math.sqrt(n))
    raw=float(np.linalg.norm([r['SE_L_raw'] for r in seeds])/n);block=float(np.linalg.norm([r['SE_L_block10k'] for r in seeds])/n);se=max(se_seed,raw,block)
    shift=float(np.mean([r['half_difference'] for r in seeds]));halfse=float(np.linalg.norm([r['half_SE'] for r in seeds])/n);z=abs(shift)/halfse if halfse else (0 if shift==0 else None)
    ess={}
    for gas in ['CO2','N2']:
        ls=float(logsumexp([r['gas'][gas]['log_sum_w'] for r in seeds]));ls2=float(logsumexp([r['gas'][gas]['log_sum_w2'] for r in seeds]))
        ess[gas]=float(math.exp(2*ls-ls2))
    reasons=[]
    if se>.10:reasons.append('SE_L_GT_0P10')
    for g,e in ess.items():
        if e<1000:reasons.append(g+'_ESS_LT_1000')
    if z is None or z>4.5:reasons.append('HALF_STATIONARITY')
    h=float(t.ppf(.975,n-1)*se);hf=float(t.ppf(1-.05/(2*72),n-1)*se)
    return dict(L=float(v.mean()),n_seeds=n,SE=se,SE_between=se_seed,SE_within_raw=raw,SE_within_block10k=block,
        CI95_lower=float(v.mean()-h),CI95_upper=float(v.mean()+h),family95_lower=float(v.mean()-hf),family95_upper=float(v.mean()+hf),
        pooled_ESS=ess,half_difference=shift,half_z=z,precision_pass=not reasons,unresolved=';'.join(reasons))
def conditions_for_trace(alias,seed):
    folder,u0,native=trace_arrays(alias,seed);out=folder/'conditions';out.mkdir(exist_ok=True)
    configs=json.loads((BASE/'protocol.json').read_text());diag={}
    corner_logs={'00':-np.asarray(u0),'10':-np.asarray(native[:,:,0]),'11':-np.asarray(native[:,:,0])-np.asarray(native[:,:,1]),'01':-np.asarray(u0)-np.asarray(native[:,:,1])}
    for code,logs in corner_logs.items():diag[code]=single(logs)
    # Measured covariance for the whole four-corner expression on identical poses.
    zi=influence(corner_logs['11'])-influence(corner_logs['10'])-influence(corner_logs['01'])+influence(corner_logs['00'])
    zr=influence(corner_logs['01'])-influence(corner_logs['00'])
    diag['I_common']=dict(value=diag['11']['L']-diag['10']['L']-diag['01']['L']+diag['00']['L'],SE_raw=float(zi.std(ddof=1)/math.sqrt(len(zi))),SE_block10k=float(zi.reshape(-1,10000).mean(axis=1).std(ddof=1)/10))
    diag['reverse']=dict(value=diag['01']['L']-diag['00']['L'],SE_raw=float(zr.std(ddof=1)/math.sqrt(len(zr))),SE_block10k=float(zr.reshape(-1,10000).mean(axis=1).std(ddof=1)/10))
    overlaps=[];lamlogs=[]
    for lam in configs['lambda_grid']:
        n=configs['attempts_per_gas_interior_lambda']
        logs=-((1-lam)*np.asarray(u0[:,:n])+lam*np.asarray(native[:,:n,0]));lamlogs.append(logs)
        if lam not in [0,1]:
            name=f'lambda_{round(lam*100):03d}';result=dict(alias=alias,seed=seed,condition=name,lambda_value=lam,status='COMPLETE',attempts_per_gas=n,**single(logs))
            p=out/(name+'.json')
            if not p.exists():dump(p,result)
    p=out/'01.json'
    if not p.exists():dump(p,dict(alias=alias,seed=seed,condition='01',lambda_value=None,status='COMPLETE',attempts_per_gas=1000000,**diag['01']))
    for j,(la,lb) in enumerate(zip(lamlogs[:-1],lamlogs[1:])):
        for gi,gas in enumerate(['CO2','N2']):
            bc=float(math.exp(logsumexp(.5*(la[gi]+lb[gi]))-.5*(logsumexp(la[gi])+logsumexp(lb[gi]))))
            overlaps.append(dict(alias=alias,seed=seed,gas=gas,pair=f"lambda_{configs['lambda_grid'][j]}_to_{configs['lambda_grid'][j+1]}",n=la.shape[1],BC=bc))
    for x,y in [('00','01'),('10','11')]:
        for gi,gas in enumerate(['CO2','N2']):
            a,b=corner_logs[x][gi],corner_logs[y][gi];bc=float(math.exp(logsumexp(.5*(a+b))-.5*(logsumexp(a)+logsumexp(b))))
            overlaps.append(dict(alias=alias,seed=seed,gas=gas,pair=x+'_to_'+y,n=len(a),BC=bc))
    dump(folder/'diagnostics.json',dict(alias=alias,seed=seed,corners=diag,overlaps=overlaps))
    return diag
def control_gate():
    config=json.loads((BASE/'protocol.json').read_text());rows=[];stats=[]
    for seed in config['seed_labels']:
        folder,u0,native=trace_arrays('M002',seed)
        stats.append({code:single(logs) for code,logs in {'00':-np.asarray(u0),'10':-np.asarray(native[:,:200000,0]),'11':-np.asarray(native[:,:,0])-np.asarray(native[:,:,1])}.items()})
    for mode,code in [('lj_only','10'),('full','11')]:
        old=original_rows('M002',mode);factors=[]
        for seed in config['seed_labels']:
            p=ROOT/f'evidence/raspa/base/work/M002__{mode}__s{seed}/output/output_298_1e+05.s0.txt';text=p.read_text(encoding='utf8',errors='replace')
            B=[float(x) for x in re.findall(r'Average Rosenbluth weight:\s*([\d.eE+\-]+)',text)]
            K=[float(x) for x in re.findall(r'Average Henry coefficient:\s*([\d.eE+\-]+).*?\[mol/kg/Pa\]',text)]
            assert len(B)==len(K)==2
            factors.extend(math.log(k/b) for k,b in zip(K,B))
        assert max(factors)-min(factors)<2e-6,'Gas-specific Henry normalization mismatch'
        logfactor=float(np.mean(factors))
        for gas in ['CO2','N2']:
            values=np.array([r[code]['gas'][gas]['logB']+logfactor for r in stats]);between=float(values.std(ddof=1)/math.sqrt(3))
            within=max(float(np.linalg.norm([r[code]['gas'][gas][key] for r in stats])/3) for key in ['SE_logB_raw','SE_logB_block10k'])
            snew=max(between,within);ref=old['gas'][gas];difference=float(values.mean()-ref['mean_logKH']);se=math.hypot(snew,ref['SE'])
            df=min(2,ref['n']-1);h=float(t.ppf(.975,df)*se);hf=float(t.ppf(1-.05/(2*6),df)*se)
            rows.append(dict(state=code,gas=gas,new_mean_logKH=float(values.mean()),reference_mean_logKH=ref['mean_logKH'],log_difference=difference,SE_combined=se,CI95_lower=difference-h,CI95_upper=difference+h,family95_lower=difference-hf,family95_upper=difference+hf,passed=abs(difference)<=h,normalization_logfactor=logfactor,
                interpretation='Independent-stream Monte Carlo consistency, not equivalence or universal convergence.'))
    for gas in ['CO2','N2']:rows.append(dict(state='00',gas=gas,log_difference=0.,passed=True,interpretation='All1m preserved weights/stream hashes authenticated by preparation; unchanged kernel.'))
    status='PASS' if all(r['passed'] for r in rows) else 'STOP_REQUIRES_PHYSICAL_DIAGNOSIS'
    write(BASE/'control/endpoint_comparisons.csv',rows);dump(BASE/'control/endpoint_gate.json',dict(status=status,comparisons=rows,
        fixed_pose_pass=True,source_backend_sha256=sha(BASE/'fixed_position_energy_frozen.py'),note='No other framework production until PASS. Numerical consistency does not prove equivalence.'))
    print(json.dumps(dict(status=status,comparisons=rows),indent=2))
    if status=='PASS':
        for seed in config['seed_labels']:conditions_for_trace('M002',seed)
        from run import progress
        progress(dict(stage='M002_GATE_PASS_READY_FOR_PRODUCTION',completed=24,running_jobs=0,failed_jobs=0,current='M002 endpoints validated'))
    return status
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--control-gate',action='store_true');args=a.parse_args()
    if args.control_gate:raise SystemExit(0 if control_gate()=='PASS' else 2)
