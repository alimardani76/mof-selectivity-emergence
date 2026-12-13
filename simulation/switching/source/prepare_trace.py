"""Re-evaluate the validated WCA kernel on its preserved configurations for cross-scoring."""
from pathlib import Path
import argparse,sys,json,hashlib,time,os
import numpy as np
ROOT=Path(__file__).resolve().parents[2];BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'work/phase1c_corrected_wca_20261114/scripts'))
from wca_model import Model,quat_directions,R_ENGINE,T,sha
def main(alias,seed):
    protocol=json.loads((BASE/'protocol.json').read_text());assert alias in protocol['panel'] and seed in protocol['seed_labels']
    folder=BASE/'traces'/f'{alias}_s{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'prepared.json').exists():return
    assert sha(ROOT/'work/phase1c_corrected_wca_20261114/scripts/wca_model.py')=='7f32df788cc05a02d1e4ae556f7c4634ba2f91eb91d37246673f191bc45854e0'
    pose=np.lib.format.open_memmap(folder/'poses.npy',mode='w+',dtype='float64',shape=(1000000,6))
    energy=np.lib.format.open_memmap(folder/'wca_reduced.npy',mode='w+',dtype='float64',shape=(2,1000000))
    models=[Model(alias,g) for g in ['CO2','N2']];assert np.max(abs(models[0].H-models[1].H))<1e-12
    old=[];records=[]
    for gas in ['CO2','N2']:
        f=ROOT/f'work/phase1c_corrected_wca_20261114/jobs/{alias}/{gas}/s{seed}'
        old.append(np.load(f/'weights.npy',mmap_mode='r'));records.append(json.loads((f/'result.json').read_text()))
    assert records[0]['configuration_draw_hashes']==records[1]['configuration_draw_hashes']
    entropy=[20261114,int(alias[1:]),seed];rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))
    maxerr=0.;started=time.time()
    for chunk,k in enumerate(range(0,1000000,10000)):
        frac=rng.random((10000,3));axes=quat_directions(rng.random((10000,3)))
        assert hashlib.sha256(frac.tobytes()+axes.tobytes()).hexdigest()==records[0]['configuration_draw_hashes'][chunk]
        centers=frac@models[0].H;pose[k:k+10000,:3]=centers;pose[k:k+10000,3:]=axes
        for gi,m in enumerate(models):
            v=m.energies(centers,axes)/(R_ENGINE*T);energy[gi,k:k+10000]=v
            e=float(np.max(abs(np.exp(-v)-old[gi][k:k+10000])));maxerr=max(maxerr,e);assert e<2e-13
    pose.flush();energy.flush();del pose,energy
    result=dict(alias=alias,seed=seed,rng_entropy=entropy,attempts_per_gas=1000000,
        wca_weight_max_difference=maxerr,preserved_configuration_hashes_verified=True,cell=models[0].H.tolist(),
        sources=[m.source_hashes for m in models],poses_sha256=sha(folder/'poses.npy'),wca_reduced_sha256=sha(folder/'wca_reduced.npy'),
        elapsed_seconds=time.time()-started,meaning='Cross-scoring of exactly preserved WCA configurations; no new WCA Monte Carlo job or sampler.')
    (folder/'prepared.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('Prepared',alias,seed,'WCA weights/configurations authenticated',maxerr,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('alias');ap.add_argument('seed',type=int);a=ap.parse_args();main(a.alias,a.seed)
