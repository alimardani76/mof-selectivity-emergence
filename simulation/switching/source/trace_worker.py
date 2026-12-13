"""Native3.0.29 LJ/Coulomb cross-energies on the exact preserved paired poses."""
from pathlib import Path
import argparse,os,json,time,traceback,datetime,re
import numpy as np
from backend import ROOT,BASE,load,sha
def atomic(path,value):
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')
    for attempt in range(100):
        try:os.replace(tmp,path);return
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
def main(alias,seed):
    protocol=json.loads((BASE/'protocol.json').read_text());assert alias in protocol['panel'] and seed in protocol['seed_labels']
    folder=BASE/'traces'/f'{alias}_s{seed}';prepared=json.loads((folder/'prepared.json').read_text())
    if (folder/'native_result.json').exists():return
    assert prepared['poses_sha256']==sha(folder/'poses.npy')
    status=dict(status='RUNNING',alias=alias,seed=seed,pid=os.getpid(),state='01/lambda common native trace',gas='CO2',completed_attempts=0,total_attempts=1000000)
    atomic(folder/'status.json',status);started=time.time();ns=load();Factory=ns['FixedPositionEnergy'];pose=np.load(folder/'poses.npy',mmap_mode='r')
    # Resume at full10k chunks; no completed trace is executed twice.
    target=folder/'native_reduced.npy';checkpoint=folder/'native_checkpoint.json'
    if checkpoint.exists():
        cp=json.loads(checkpoint.read_text());out=np.lib.format.open_memmap(target,mode='r+')
    else:
        assert not target.exists(),'Uncommitted native file requires inspection, not overwrite'
        out=np.lib.format.open_memmap(target,mode='w+',dtype='float64',shape=(2,1000000,2));cp={'next':[0,0]}
    provenance=[]
    try:
        for gi,gas in enumerate(['CO2','N2']):
            full=Factory(alias,gas,'full');assert np.max(abs(full.cell-np.array(prepared['cell'])))<3e-11
            assert full.temperature==298
            raw_full=json.loads(full.ff_path.read_text());raw_lj=json.loads(ns['RESOLVER'].project(f'distribution/ARCMOF_MECH_V1_PC2/templates/{alias}/lj_only/force_field.json').read_text())
            assert raw_full['SelfInteractions']==raw_lj['SelfInteractions']
            assert [(p['name'],p['mass'],p['element']) for p in raw_full['PseudoAtoms']]==[(p['name'],p['mass'],p['element']) for p in raw_lj['PseudoAtoms']]
            beta=1/(ns['KB']*full.temperature);provenance.append(full.provenance)
            for k in range(cp['next'][gi],1000000,10000):
                for i in range(k,k+10000):
                    result=full.energy(pose[i,:3],pose[i,3:])
                    v=result['vdw_internal']*beta;c=result['electrostatic_internal']*beta
                    assert np.isfinite(v) and np.isfinite(c)
                    if i%10000==0:assert abs(v+c+result['log_weight'])<max(1e-8,1e-11*abs(result['log_weight']))
                    out[gi,i,0]=v;out[gi,i,1]=c
                out.flush();cp['next'][gi]=k+10000;atomic(checkpoint,cp)
                status.update(gas=gas,completed_attempts=k+10000);atomic(folder/'status.json',status)
        del out
        result=dict(alias=alias,seed=seed,status='COMPLETE',native_backend_version='3.0.29',provenance=provenance,
            columns=['U_LJ_over_kBT','U_Coulomb_over_kBT'],gas_order=['CO2','N2'],attempts_per_gas=1000000,
            native_reduced_sha256=sha(target),pose_sha256=prepared['poses_sha256'],elapsed_seconds=time.time()-started,
            complete_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),backend_source_sha256=sha(BASE/'fixed_position_energy_frozen.py'))
        atomic(folder/'native_result.json',result);status.update(status='COMPLETE',gas='both',completed_attempts=1000000);atomic(folder/'status.json',status)
        print('COMPLETE',alias,seed,result['elapsed_seconds'],flush=True)
    except BaseException as exc:
        status.update(status='FAILED',error=str(exc));atomic(folder/'status.json',status);raise
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('alias');ap.add_argument('seed',type=int);a=ap.parse_args();main(a.alias,a.seed)
