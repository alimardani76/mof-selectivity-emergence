"""Atomic, append-only completed results and OS-released Windows job locks."""
from pathlib import Path
import os,json,hashlib,msvcrt,time
import numpy as np
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(x):return (json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('utf8')
def object_hash(x):return hashlib.sha256(canonical(x)).hexdigest()
def confined(p):
 p=Path(p).resolve();assert p.is_relative_to(BASE),f'Refusing write outside Phase1C: {p}';return p
def immutable_json(p,obj):
 p=confined(p);p.parent.mkdir(parents=True,exist_ok=True);data=canonical(obj)
 if p.exists():
  assert p.read_bytes()==data,f'Immutable record conflict: {p}'
  return
 tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
 with tmp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
 try:os.link(tmp,p)
 finally:tmp.unlink(missing_ok=True)
def checkpoint_json(p,obj):
 p=confined(p);tmp=p.with_name(p.name+'.tmp')
 with tmp.open('wb') as f:f.write(canonical(obj));f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
class JobLock:
 def __init__(self,p):self.path=confined(p);self.file=None
 def __enter__(self):
  self.path.parent.mkdir(parents=True,exist_ok=True);self.file=self.path.open('a+b')
  self.file.seek(0,2)
  if self.file.tell()==0:self.file.write(b'0');self.file.flush()
  self.file.seek(0)
  try:msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
  except OSError:self.file.close();raise RuntimeError('DUPLICATE_ACTIVE_JOB')
  return self
 def __exit__(self,*args):
  self.file.seek(0);msvcrt.locking(self.file.fileno(),msvcrt.LK_UNLCK,1);self.file.close()
def new_rng(spec):
 return np.random.Generator(np.random.PCG64(np.random.SeedSequence(spec['rng_entropy'])))
def draw_chunk(rng,n):
 # Same order/shapes as Phase1B; positions then quaternion uniforms per10k.
 return rng.random((n,3)),rng.random((n,3))
def verify_result(folder,spec):
 folder=Path(folder);p=folder/'result.json'
 if not p.exists():return None
 x=json.loads(p.read_text());assert x['job_config_sha256']==object_hash(spec) and x['attempts']==spec['attempts'] and x['status']=='COMPLETE'
 for name,h in x['output_sha256'].items():assert sha(folder/name)==h,f'Completed output hash mismatch: {folder/name}'
 return x
def begin_weights(folder,spec):
 folder=confined(folder);partial=folder/'weights.partial.npy';final=folder/'weights.npy';cp=folder/'checkpoint.json';config_hash=object_hash(spec)
 if cp.exists():
  state=json.loads(cp.read_text());assert state['job_config_sha256']==config_hash
  path=final if final.exists() else partial;assert path.exists();arr=np.load(path,mmap_mode='r' if final.exists() else 'r+')
  assert arr.shape==(spec['attempts'],) and arr.dtype==np.float64
  for c in state['chunks']:
   data=np.asarray(arr[c['start']:c['end']]);assert hashlib.sha256(data.tobytes()).hexdigest()==c['sha256'],'Checkpoint committed data mismatch'
  assert state['next_attempt']==sum(c['end']-c['start'] for c in state['chunks'])
  rng=new_rng(spec);rng.bit_generator.state=state['rng_state'];return arr,rng,state
 assert not partial.exists() and not final.exists(),'Orphan output without checkpoint: stop, do not overwrite'
 arr=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float64,shape=(spec['attempts'],));arr[:]=np.nan;arr.flush();rng=new_rng(spec)
 state=dict(job_config_sha256=config_hash,next_attempt=0,rng_state=rng.bit_generator.state,chunks=[])
 checkpoint_json(cp,state);return arr,rng,state
def commit_chunk(folder,arr,rng,state,start,end,draw_hash):
 assert state['next_attempt']==start;arr.flush();data=np.asarray(arr[start:end]);assert np.isfinite(data).all() and (data>=0).all()
 state['chunks'].append(dict(start=start,end=end,sha256=hashlib.sha256(data.tobytes()).hexdigest(),configuration_draw_sha256=draw_hash));state.update(next_attempt=end,rng_state=rng.bit_generator.state);checkpoint_json(Path(folder)/'checkpoint.json',state)
def finalize_weights(folder):
 folder=confined(folder);src=folder/'weights.partial.npy';dst=folder/'weights.npy'
 if not dst.exists():os.link(src,dst)
 if src.exists():src.unlink()
 return dst
