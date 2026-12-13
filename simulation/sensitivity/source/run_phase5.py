"""Bounded reuse of Phase4 subprocess/thread-pool runner; no blocked-arm execution."""
import sys,os,json,time,subprocess,concurrent.futures as cf
from models import BASE,ROOT,P4,dump
sys.path.insert(0,str(P4));from run import native_env,NATIVE,PY
from trace_worker import atomic

def run_trace(alias,seed):
    f=BASE/'traces/guest'/f'{alias}_s{seed}';f.mkdir(parents=True,exist_ok=True)
    if (f/'native_result.json').exists():return
    prep=os.environ.copy();prep.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8')
    for label,cmd,e in [('prepare',[str(PY),str(BASE/'prepare_trace.py'),alias,str(seed)],prep),('native',[str(NATIVE),'-X','faulthandler',str(BASE/'native_worker.py'),alias,str(seed)],native_env())]:
        # Keep prior failed/resumed logs rather than truncate them.
        with (f/(label+'.stdout.log')).open('a',encoding='utf8') as o,(f/(label+'.stderr.log')).open('a',encoding='utf8') as err:
            code=subprocess.run(cmd,cwd=ROOT,env=e,stdout=o,stderr=err).returncode
        if code:
            atomic(f/'status.json',dict(status='FAILED',arm='guest',alias=alias,seed=seed,state=label,error=f'{label} exited{code}; inspect saved logs'))
            raise RuntimeError(f'{alias}/{seed} {label} exited{code}')
    print('TRACE_COMPLETE',alias,seed,flush=True)

def main():
    p=BASE/'protocol.json';cfg=json.loads(p.read_text());assert cfg['arms']['charge']['status']=='BLOCKED'
    assert cfg['arms']['guest']['status'] in ['VALIDATED','RUNNING','COMPLETE']
    assert json.loads((BASE/'control/guest_native_gate.json').read_text())['status']=='PASS'
    assert cfg['workers']<=7
    cfg.setdefault('production_start_epoch',time.time());cfg['stage']='GUEST_PRODUCTION';cfg['arms']['guest']['status']='RUNNING';atomic(p,cfg)
    jobs=[(a,s) for a in cfg['panel'] for s in cfg['seed_labels']];assert len(jobs)==18 and len(set(jobs))==18
    with cf.ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
        futures=[pool.submit(run_trace,*j) for j in jobs]
        for f in cf.as_completed(futures):f.result()
    assert len(list((BASE/'traces/guest').glob('*/conditions/*.json')))==54
    cfg=json.loads(p.read_text());cfg['stage']='PRODUCTION_COMPLETE';cfg['arms']['guest']['status']='COMPLETE';cfg['production_complete_epoch']=time.time();atomic(p,cfg)
if __name__=='__main__':main()
