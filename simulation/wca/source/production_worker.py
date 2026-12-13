"""Restartable1e6-attempt wrapper; unchanged Phase1B isotropic/energy kernel."""
import argparse,datetime,os,sys,json,time,hashlib,importlib.metadata,platform
from wca_model import Model,quat_directions,T,R_ENGINE,BASE,ROOT,sha
import numpy as np
from state_io import *
def complete_job(folder,spec,fixture=None,interrupt_after=None):
 folder=confined(folder)
 with JobLock(folder/'execution.lock'):
  done=verify_result(folder,spec)
  if done:return 'SKIPPED_COMPLETED',done
  if fixture is None:
   frozen=json.loads((BASE/'FROZEN_EXECUTION.json').read_text());assert frozen['preflight_required']
   for name,h in frozen['code_sha256'].items():assert sha(ROOT/name)==h,'Frozen executable code changed'
   modelcfg=json.loads((ROOT/spec['model_config_file']).read_text());assert sha(ROOT/spec['model_config_file'])==spec['model_config_sha256'];m=Model(spec['alias'],spec['gas']);assert m.source_hashes==modelcfg['model_sources'];assert sha(ROOT/modelcfg['cif']['path'])==modelcfg['cif']['sha256']
  arr,rng,cp=begin_weights(folder,spec);start_time=time.time();attempt=len(list(folder.glob('execution_attempt_*.json')))+1
  immutable_json(folder/f'execution_attempt_{attempt:03d}.json',dict(pid=os.getpid(),command=[sys.executable,*sys.argv],cwd=os.getcwd(),start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_config_sha256=object_hash(spec),resume_at_attempt=cp['next_attempt'],kernel_sha256=sha(BASE/'scripts/wca_model.py'),fixture_only=fixture is not None))
  # A copied fixture is used only by preflight; never by production manifests.
  for k in range(cp['next_attempt'],spec['attempts'],10000):
   n=min(10000,spec['attempts']-k);fractional,u=draw_chunk(rng,n);directions=quat_directions(u);drawhash=hashlib.sha256(fractional.tobytes()+directions.tobytes()).hexdigest()
   if fixture is None:values=np.exp(-m.energies(fractional@m.H,directions)/(R_ENGINE*T))
   else:values=fixture[k:k+n]
   assert np.isfinite(values).all() and (values>=0).all() and (values<=1+1e-12).all(),'Invalid repulsive insertion factor'
   arr[k:k+n]=values;commit_chunk(folder,arr,rng,cp,k,k+n,drawhash)
   if interrupt_after is not None and cp['next_attempt']>=interrupt_after:raise InterruptedError('REGISTERED_PREFLIGHT_INTERRUPTION_AFTER_COMMITTED_CHUNK')
  del arr;path=finalize_weights(folder);weights=np.load(path,mmap_mode='r');n=len(weights);b=weights.reshape(-1,500).mean(axis=1);sq=(weights.reshape(-1,500)**2).sum(axis=1);blocks=weights.reshape(-1,10000).mean(axis=1);total=float(weights.sum());total2=float(np.dot(weights,weights));stats=folder/'blocks.npz'
  if not stats.exists():
   temp=folder/'blocks.tmp.npz';np.savez(temp,B_batch500=b,sum_w2_batch500=sq,B_block10000=blocks,cumulative_B=np.cumsum(b)/np.arange(1,len(b)+1));os.link(temp,stats);temp.unlink()
  result=dict(status='COMPLETE',alias=spec['alias'],mof_id=spec['mof_id'],gas=spec['gas'],seed_label=spec['seed_label'],stream_id=spec['stream_id'],rng_entropy=spec['rng_entropy'],rng_algorithm='NumPy PCG64 with SeedSequence',rng_final_state_sha256=object_hash(cp['rng_state']),configuration_draw_hashes=[x['configuration_draw_sha256'] for x in cp['chunks']],job_config_sha256=object_hash(spec),attempts=n,B_cumulative=total/n,sum_w=total,sum_w2=total2,weight_concentration_ESS=total*total/total2 if total2>0 else 0.,SE_B_raw=float(weights.std(ddof=1)/np.sqrt(n)),SE_B_batch500=float(b.std(ddof=1)/np.sqrt(len(b))),SE_B_block10000=float(blocks.std(ddof=1)/np.sqrt(len(blocks))),prefix_B={str(k):float(np.mean(weights[:k])) for k in [250000,500000,750000,1000000] if k<=n},R_ENGINE=R_ENGINE,T=T,kernel_sha256=sha(BASE/'scripts/wca_model.py'),elapsed_this_attempt_seconds=time.time()-start_time,execution_attempts=attempt,complete_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),software={x:importlib.metadata.version(x) for x in ['numpy','scipy','numba','llvmlite']},python=sys.version,platform=platform.platform(),output_sha256={'weights.npy':sha(path),'blocks.npz':sha(stats),'checkpoint.json':sha(folder/'checkpoint.json')},fixture_only=fixture is not None)
  immutable_json(folder/'result.json',result);return 'EXECUTED_COMPLETE',result
def main():
 ap=argparse.ArgumentParser();ap.add_argument('job_config');args=ap.parse_args();path=Path(args.job_config).resolve();assert path.is_relative_to(BASE/'jobs');spec=json.loads(path.read_text());assert spec['attempts']==1000000 and spec['phase']=='PRODUCTION';pre=json.loads((BASE/'preflight/PREFLIGHT.json').read_text());assert pre['status']=='PASS','Preflight not passed'
 status,result=complete_job(path.parent,spec);print(json.dumps(dict(status=status,job_id=spec['job_id'],B=result['B_cumulative']),sort_keys=True))
if __name__=='__main__':main()
