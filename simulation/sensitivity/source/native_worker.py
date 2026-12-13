"""Existing native fixed-pose worker, restricted to the validated guest pair."""
import sys,os,json,time,datetime,hashlib
import numpy as np
from models import BASE,ROOT,P4,native,sha
sys.path.insert(0,str(P4));from trace_worker import atomic
from analyze import single

def main(alias,seed):
    cfg=json.loads((BASE/'protocol.json').read_text());assert cfg['arms']['guest']['status'] in ['VALIDATED','RUNNING','COMPLETE']
    assert alias in cfg['panel'] and seed in cfg['seed_labels'];f=BASE/'traces/guest'/f'{alias}_s{seed}'
    if (f/'native_result.json').exists():return
    prepared=json.loads((f/'prepared.json').read_text());assert sha(ROOT/prepared['source_pose'])==prepared['pose_sha256']
    for p,h in prepared['model_hashes'].items():assert sha(ROOT/p)==h
    poses=np.load(ROOT/prepared['source_pose'],mmap_mode='r');ns=native('guest');Factory=ns['FixedPositionEnergy']
    target=f/'native_reduced.npy';cpfile=f/'native_checkpoint.json'
    if cpfile.exists():cp=json.loads(cpfile.read_text());out=np.lib.format.open_memmap(target,mode='r+')
    else:
        assert not target.exists(),'Uncommitted native file requires inspection'
        cp={'next':[0,0]};out=np.lib.format.open_memmap(target,mode='w+',dtype='float64',shape=(2,1000000,2))
    status=dict(status='RUNNING',arm='guest',alias=alias,seed=seed,pid=os.getpid(),state='full/lj_only',gas='CO2',completed_attempts=0,total_attempts=1000000)
    atomic(f/'status.json',status);started=time.time();provenance=[]
    def extract(state,n):
        p=f/'conditions'/f'{state}.json'
        if p.exists():return
        logs=-np.asarray(out[:,:n,0])
        if state=='full':logs=logs-np.asarray(out[:,:n,1])
        result=dict(arm='guest',alias=alias,seed=seed,state=state,status='COMPLETE',attempts_per_gas=n,
            complete_epoch=time.time(),elapsed_seconds=time.time()-started,**single(logs),
            scored_log_weights_sha256=hashlib.sha256(np.ascontiguousarray(logs).tobytes()).hexdigest(),
            native_array='native_reduced.npy',model_hashes=prepared['model_hashes'],source_pose=prepared['source_pose'],
            pose_sha256=prepared['pose_sha256'],command=[sys.executable]+sys.argv)
        atomic(p,result)
    try:
        for gi,gas in enumerate(['CO2','N2']):
            model=Factory(alias,gas,'full');assert np.max(abs(model.cell-np.array(prepared['cell'])))<3e-11
            assert model.temperature==298;provenance.append(model.provenance);beta=1/(ns['KB']*298)
            for k in range(cp['next'][gi],1000000,10000):
                for i in range(k,k+10000):
                    r=model.energy(poses[i,:3],poses[i,3:]);v=r['vdw_internal']*beta;c=r['electrostatic_internal']*beta
                    assert np.isfinite(v) and np.isfinite(c)
                    if i%10000==0:assert abs(v+c+r['log_weight'])<max(1e-8,1e-11*abs(r['log_weight']))
                    out[gi,i,0]=v;out[gi,i,1]=c
                out.flush();cp['next'][gi]=k+10000;atomic(cpfile,cp)
                status.update(gas=gas,completed_attempts=k+10000);atomic(f/'status.json',status)
                if gi==1 and k+10000>=200000:extract('lj_only',200000)
        extract('full',1000000)
        atomic(f/'native_result.json',dict(status='COMPLETE',arm='guest',alias=alias,seed=seed,provenance=provenance,
            native_reduced_sha256=sha(target),pose_sha256=prepared['pose_sha256'],model_hashes=prepared['model_hashes'],
            elapsed_seconds=time.time()-started,complete_epoch=time.time(),native_backend_version='3.0.29',
            backend_source_sha256=sha(P4/'fixed_position_energy_frozen.py')))
        status.update(status='COMPLETE',gas='both',state='all',completed_attempts=1000000);atomic(f/'status.json',status)
        print('COMPLETE',alias,seed,flush=True)
    except BaseException as e:
        status.update(status='FAILED',error=str(e));atomic(f/'status.json',status);raise
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
