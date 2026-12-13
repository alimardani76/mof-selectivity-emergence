"""One entry point: 48 paired gas/stream jobs, two gates, automatic analysis."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse, concurrent.futures as cf, json, time, sys, hashlib, subprocess, contextlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from prepare import BASE,DATA,SPEC,fetch,verify
from model import Model,poses,GASES
CHUNK=10000; N=1000000; PREFIX=200000; SEEDS=(58101,58102,58103)
LAM=np.array([0,.05,.1,.2,.35,.5,.7,.85,1.]); ALIASES=tuple(SPEC['structures'])

def atomic_json(path,x):
    p=path.with_suffix('.tmp');p.write_text(json.dumps(x,indent=2,allow_nan=False));p.replace(path)
def save(path,arr):
    tmp=path.with_suffix('.tmp');
    with tmp.open('wb') as f:np.save(f,arr);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def jobdir(out,alias,seed,gas):return Path(out)/'traces'/alias/str(seed)/gas
def read_trace(out,alias,seed,gas,n=N):
    d=jobdir(out,alias,seed,gas); chunks=[]
    for i in range(n//CHUNK):
        a=np.load(d/f'{i:03}.npy',allow_pickle=False)
        if a.shape!=(CHUNK,2) or not np.isfinite(a[:,1]).all() or np.isnan(a[:,0]).any() or (a[:,0]<0).any():raise ValueError(f'Corrupt energy chunk {d}/{i}')
        chunks.append(a)
    return np.concatenate(chunks)
def run_job(arg):
    out,alias,seed,gas,n=arg;d=jobdir(out,alias,seed,gas);d.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();rng=np.random.default_rng(np.random.SeedSequence([20261114,int(alias[1:]),seed]));m=Model(alias,gas)
    for i in range(n//CHUNK):
        centers,axes=poses(rng,CHUNK,m.H);p=d/f'{i:03}.npy'
        if p.exists():
            v=np.load(p,allow_pickle=False)
            if v.shape!=(CHUNK,2) or np.isnan(v).any():raise ValueError(f'Bad checkpoint: {p}')
            continue
        v=m.energy(centers,axes)
        if not np.isfinite(v[:,1]).all() or np.isnan(v[:,0]).any() or (v[:,0]<0).any():raise ValueError('Nonfinite complement or invalid WCA')
        save(p,v)
    return alias,seed,gas,round(time.monotonic()-start,2)

def gate(out,n,aliases=ALIASES,seeds=SEEDS):
    ref=pd.read_csv(DATA/'data/interaction/04_SEED_RESULTS.csv');ref=ref[ref.origin!='REUSED_ORIGINAL_RASPA']
    rows=[]
    for a in aliases:
        for seed in seeds:
            for g in GASES:
                x=read_trace(out,a,seed,g,n)
                for l in (LAM[1:-1] if n==PREFIX else [0.,1.]):
                    state=f'lambda_{int(round(l*100)):03d}' if n==PREFIX else ('00' if l==0 else '10')
                    r=ref[(ref.alias==a)&(ref.seed_label==seed)&(ref.state_or_condition==state)]
                    if len(r)!=1:raise RuntimeError(f'Missing archived comparison {a} {seed} {state}')
                    r=r.iloc[0];assert int(r[g+'_n'])==n
                    val=logsumexp(-x[:,0]-l*x[:,1])-np.log(n);expected=float(r[g+'_logB']);err=abs(val-expected)
                    # Numerical replay tolerance, not an uncertainty interval; no adjustment to match target values.
                    tol=2e-5;rows.append(dict(alias=a,seed=seed,gas=g,state=state,n=n,new_logB=val,archived_logB=expected,abs_error=err,tolerance=tol,passed=err<=tol))
    df=pd.DataFrame(rows);df.to_csv(Path(out)/f'replay_gate_{n}.csv',index=False)
    if not df.passed.all():raise RuntimeError(f'Replay gate failed: {sum(~df.passed)}/{len(df)} mismatches; max error {df.abs_error.max():.6g}. Inspect replay_gate_{n}.csv; no manuscript results released.')
    print(f'PASS: {len(df)} archived comparisons, max logB error {df.abs_error.max():.3g}',flush=True)

@contextlib.contextmanager
def lock(out):
    p=Path(out)/'.run.lock';f=p.open('a+b');f.write(b'0');f.flush();f.seek(0)
    try:
        if os.name=='nt':
            import msvcrt;msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl;fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    finally:f.close()

def launch(out,n,workers):
    jobs=[(str(out),a,s,g,n) for a in ALIASES for s in SEEDS for g in GASES];pending=[j for j in jobs if not all((jobdir(*j[:4])/f'{i:03}.npy').exists() for i in range(n//CHUNK))]
    if not pending:print('Stage already complete:',n,flush=True);return
    # Compile once before spawning 32 workers; avoid concurrent JIT compilation and nested BLAS threads.
    m=Model(ALIASES[0],GASES[0]);m.energy(np.array([[.12,.34,.56]])@m.H,np.array([[0.,0.,1.]]))
    print(f'Stage {n:,} per gas-stream: {len(pending)} pending jobs, {min(workers,len(pending))} workers',flush=True)
    start=time.monotonic()
    with cf.ProcessPoolExecutor(max_workers=min(workers,len(pending))) as ex:
        futures=[ex.submit(run_job,j) for j in pending]
        for i,f in enumerate(cf.as_completed(futures),1):
            result=f.result();print(f'{i}/{len(pending)} {result}',flush=True)
    print(f'Stage elapsed {(time.monotonic()-start)/60:.1f} minutes',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=32);p.add_argument('--out',type=Path,default=BASE/'results');p.add_argument('--repo',help='Pinned local checkout instead of automatic download');p.add_argument('--preflight-only',action='store_true');p.add_argument('--analyze-only',action='store_true');a=p.parse_args()
    if not 1<=a.workers<=64:p.error('workers must be 1..64')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with lock(out):
        fetch(a.repo);verify()
        import platform, importlib.metadata as md
        provenance=dict(input_commit=SPEC['commit'],attempts_per_gas_stream=N,seed_labels=list(SEEDS),aliases=list(ALIASES),lambda_grid=LAM.tolist(),chunk_size=CHUNK,source_hashes={p:hashlib.sha256((BASE/p).read_bytes()).hexdigest() for p in ['model.py','run.py','analyze.py','inputs.json']},software={x:md.version(x) for x in ('numpy','scipy','numba','pandas','matplotlib')},python=sys.version,platform=platform.platform())
        prov=out/'provenance.json'
        if prov.exists() and json.loads(prov.read_text())!=provenance:raise RuntimeError('Source, input, or environment changed; use a new --out to avoid mixing traces.')
        if not prov.exists():atomic_json(prov,provenance)
        if not a.analyze_only:launch(out,PREFIX,a.workers)
        gate(out,PREFIX)
        if a.preflight_only:return
        if not a.analyze_only:launch(out,N,a.workers)
        gate(out,N)
        subprocess.run([sys.executable,str(BASE/'prior_checks/checks.py'),str(DATA),str(out/'existing_checks')],check=True)
        from analyze import analyze
        analyze(out)
        import zipfile
        target=BASE/'results_for_review.zip' if out==BASE/'results' else out/'results_for_review.zip'
        tmp=target.with_suffix('.tmp')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for path in sorted(list((out/'deliverables').glob('*'))+list((out/'existing_checks').glob('*'))+[out/'replay_gate_200000.csv',out/'replay_gate_1000000.csv',out/'provenance.json']):
                if path.is_file():z.write(path,path.relative_to(out))
        tmp.replace(target);print('SEND BACK:',target,flush=True)
if __name__=='__main__':main()
