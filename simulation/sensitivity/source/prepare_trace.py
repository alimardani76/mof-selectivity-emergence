"""Alternative guest WCA on saved isotropic poses; no baseline calculation repeats."""
import sys,json,time,os,hashlib
import numpy as np
from models import BASE,ROOT,P4,wca,sha,dump
sys.path.insert(0,str(P4))
from trace_worker import atomic
from analyze import single

def main(alias,seed):
    cfg=json.loads((BASE/'protocol.json').read_text());assert cfg['arms']['guest']['status'] in ['VALIDATED','RUNNING','COMPLETE']
    assert alias in cfg['panel'] and seed in cfg['seed_labels']
    f=BASE/'traces/guest'/f'{alias}_s{seed}';f.mkdir(parents=True,exist_ok=True);(f/'conditions').mkdir(exist_ok=True)
    if (f/'prepared.json').exists():return
    status=dict(status='PREPARING',arm='guest',alias=alias,seed=seed,pid=os.getpid(),state='wca',gas='both',completed_attempts=0,total_attempts=1000000)
    atomic(f/'status.json',status);started=time.time()
    assert sha(ROOT/'work/phase1c_corrected_wca_20261114/scripts/wca_model.py')==cfg['validated_wca_kernel_sha256']
    for p,h in cfg['model_file_sha256'].items():assert sha(ROOT/p)==h
    old=P4/'traces'/f'{alias}_s{seed}';prepared=json.loads((old/'prepared.json').read_text());assert sha(old/'poses.npy')==prepared['poses_sha256']
    poses=np.load(old/'poses.npy',mmap_mode='r');models=[wca(alias,g) for g in ['CO2','N2']]
    assert np.max(abs(models[0].H-np.array(prepared['cell'])))<1e-12
    cp=f/'wca_checkpoint.json';target=f/'wca_reduced.npy'
    if cp.exists():n=json.loads(cp.read_text())['next'];out=np.lib.format.open_memmap(target,mode='r+')
    else:
        assert not target.exists(),'Uncommitted WCA file requires inspection'
        n=0;out=np.lib.format.open_memmap(target,mode='w+',dtype='float64',shape=(2,1000000))
    for k in range(n,1000000,10000):
        for gi,m in enumerate(models):out[gi,k:k+10000]=m.energies(poses[k:k+10000,:3],poses[k:k+10000,3:])/(.0019872067*298)
        out.flush();atomic(cp,dict(next=k+10000));status['completed_attempts']=k+10000;atomic(f/'status.json',status)
    r=dict(arm='guest',alias=alias,seed=seed,state='wca',status='COMPLETE',attempts_per_gas=1000000,
        complete_epoch=time.time(),elapsed_seconds=time.time()-started,**single(-np.asarray(out)),
        source_pose=str((old/'poses.npy').relative_to(ROOT)),pose_sha256=prepared['poses_sha256'],
        output_sha256=sha(target),kernel_sha256=cfg['validated_wca_kernel_sha256'],
        model_hashes=cfg['model_file_sha256'],command=[sys.executable]+sys.argv)
    atomic(f/'conditions/wca.json',r)
    atomic(f/'prepared.json',dict(alias=alias,seed=seed,arm='guest',source_pose=r['source_pose'],pose_sha256=r['pose_sha256'],
        wca_reduced_sha256=r['output_sha256'],cell=models[0].H.tolist(),model_hashes=r['model_hashes']))
    print('WCA_COMPLETE',alias,seed,flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
