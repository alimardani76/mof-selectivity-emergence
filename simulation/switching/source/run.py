"""Bounded Phase4 runner; control mode cannot launch other frameworks."""
from pathlib import Path
import os,sys,json,subprocess,concurrent.futures as cf,argparse,time
ROOT=Path(__file__).resolve().parents[2];BASE=Path(__file__).resolve().parent
PY=ROOT/'.venv/Scripts/python.exe';NATIVE=Path(r'C:\Users\KaraPardazesh\miniforge3\envs\raspa_maps\python.exe')
def progress(value):
    p=BASE/'progress.json';tmp=BASE/'progress.tmp';tmp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
    for attempt in range(100):
        try:os.replace(tmp,p);return
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
def native_env():
    e=os.environ.copy();prefix=NATIVE.parent;e.update(CONDA_PREFIX=str(prefix),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8')
    system=Path(os.environ['SystemRoot'])
    e['PATH']=os.pathsep.join(map(str,[prefix,prefix/'Library/bin',prefix/'Scripts',ROOT/'runtime/raspa3/bin',system/'System32',system]))
    e['TEMP']=e['TMP']=str(ROOT/'runtime/tmp')
    for k in ['PYTHONPATH','PYTHONHOME']:e.pop(k,None)
    return e
def run_trace(alias,seed):
    folder=BASE/'traces'/f'{alias}_s{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'native_result.json').exists():return alias,seed
    prep_env=os.environ.copy();prep_env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8')
    for name,command,e in [('prepare',[str(PY),str(BASE/'prepare_trace.py'),alias,str(seed)],prep_env),('native',[str(NATIVE),'-X','faulthandler',str(BASE/'trace_worker.py'),alias,str(seed)],native_env())]:
        with (folder/(name+'.stdout.log')).open('w',encoding='utf8') as out,(folder/(name+'.stderr.log')).open('w',encoding='utf8') as err:
            code=subprocess.run(command,cwd=ROOT,env=e,stdout=out,stderr=err).returncode
        if code!=0:raise RuntimeError(f'{alias}/{seed} {name} exited{code}; inspect its log, no model repair permitted')
    assert (folder/'native_result.json').exists()
    print('TRACE_READY',alias,seed,flush=True);return alias,seed
def main(control):
    config=json.loads((BASE/'protocol.json').read_text());panel=config['panel'][:1] if control else config['panel'][1:]
    if not control:assert json.loads((BASE/'control/endpoint_gate.json').read_text())['status']=='PASS'
    stage='M002_ENDPOINT_VALIDATION' if control else 'PRODUCTION';completed=0 if control else 24
    jobs=[(a,s) for a in panel for s in config['seed_labels']]
    workers=min(config['workers'],len(jobs))
    progress(dict(stage=stage,completed=completed,running_jobs=workers,failed_jobs=0,current=panel[0]+'/native endpoint/cross-score trace',message='Completed counts are gas-paired condition records; trace workers share the same configurations across states.'))
    try:
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            fs={pool.submit(run_trace,*j):j for j in jobs}
            for f in cf.as_completed(fs):
                alias,seed=f.result()
                if not control:
                    from analyze import conditions_for_trace
                    conditions_for_trace(alias,seed);completed+=8
                progress(dict(stage=stage,completed=completed,running_jobs=min(workers,sum(not x.done() for x in fs)),failed_jobs=0,current=alias+'/trace complete'))
        progress(dict(stage='M002_TRACES_READY_FOR_GATE' if control else 'PRODUCTION_COMPLETE',completed=completed,running_jobs=0,failed_jobs=0,current='none active'))
    except BaseException as exc:
        failed=0
        for path in (BASE/'traces').glob('*/status.json'):
            try:failed+=json.loads(path.read_text()).get('status')=='FAILED'
            except (OSError,json.JSONDecodeError):pass
        progress(dict(stage='STOPPED_ERROR',completed=completed,running_jobs=0,failed_jobs=failed,current=str(exc)));raise
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--control',action='store_true');a=ap.parse_args();main(a.control)
