"""Frozen job factory, restartable bounded campaign and registered adaptations."""
import csv,json,os,sys,datetime,subprocess,time,concurrent.futures,threading
from pathlib import Path
import numpy as np
from state_io import *
from precision import RULES,assess_folder_pairs
LOCK=threading.Lock()
def readcsv(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(p,rows):
 fields=list(dict.fromkeys(k for row in rows for k in row))
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def make_spec(model,seed_label,tier):
 assert seed_label in RULES['seed_labels'] and tier in [3,6,9,12]
 alias=model['alias'];gas=model['gas'];folder=BASE/'jobs'/alias/gas/f's{seed_label}';entropy=[20261114,model['panel_index'],seed_label];stream_id=f'P01_1C_PCG64_SS_20261114_PANEL{model["panel_index"]}_SEED{seed_label}'
 return dict(phase='PRODUCTION',job_id=f'{alias}__{gas}__s{seed_label}__P01_1C',alias=alias,mof_id=model['mof_id'],panel_index=model['panel_index'],gas=gas,seed_label=seed_label,seed_tier=tier,attempts=1000000,chunk_size=10000,batch_size=500,fixed_block_size=10000,rng_entropy=entropy,rng_algorithm='PCG64 via NumPy SeedSequence',stream_id=stream_id,rng_initial_state_sha256=object_hash(np.random.PCG64(np.random.SeedSequence(entropy)).state),gas_common_configuration=True,folder=str(folder.relative_to(ROOT)),model_config_file=model['config_file'],model_config_sha256=model['config_sha256'],rules_sha256=object_hash(RULES),kernel_sha256=model['kernel_sha256'])
def materialize(model,seed_label,tier):
 spec=make_spec(model,seed_label,tier);folder=confined(ROOT/spec['folder']);folder.mkdir(parents=True,exist_ok=True);immutable_json(folder/'job_spec.json',spec);return spec
def one_job(spec):
 folder=ROOT/spec['folder'];done=verify_result(folder,spec)
 if done:return dict(job_id=spec['job_id'],status='SKIPPED_VERIFIED_COMPLETE',B=done['B_cumulative'])
 attempt=1+max([int(p.stem.rsplit('_',1)[1]) for p in folder.glob('stdout_launch_*.log')] or [0]);command=[str(ROOT/'.venv/Scripts/python.exe'),str(BASE/'scripts/production_worker.py'),str(folder/'job_spec.json')];env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
 with (folder/f'stdout_launch_{attempt:03d}.log').open('x',encoding='utf8') as out,(folder/f'stderr_launch_{attempt:03d}.log').open('x',encoding='utf8') as err:cp=subprocess.run(command,cwd=ROOT,env=env,stdout=out,stderr=err)
 if cp.returncode:raise RuntimeError(f'Worker exit{cp.returncode}: {spec["job_id"]}; inspect preserved logs/checkpoint; no automatic scientific retry')
 result=verify_result(folder,spec);assert result is not None
 with LOCK:
  with (BASE/'logs/progress.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=spec['job_id'],status='COMPLETE',B=result['B_cumulative'],elapsed=result['elapsed_this_attempt_seconds']))+'\n')
 return dict(job_id=spec['job_id'],status='COMPLETE',B=result['B_cumulative'])
def run_round(specs,tier):
 pre=json.loads((BASE/'preflight/PREFLIGHT.json').read_text());assert pre['status']=='PASS'
 for n,h in json.loads((BASE/'FROZEN_EXECUTION.json').read_text())['code_sha256'].items():assert sha(ROOT/n)==h
 to_run=[]
 for s in specs:
  if verify_result(ROOT/s['folder'],s) is None:to_run.append(s)
 print(f'Tier{tier}: registered{len(specs)} jobs, pending{len(to_run)}; max4 workers',flush=True)
 done=len(specs)-len(to_run);executor=concurrent.futures.ThreadPoolExecutor(max_workers=4)
 futures={executor.submit(one_job,s):s for s in to_run}
 try:
  for fut in concurrent.futures.as_completed(futures):
   result=fut.result();done+=1
   if done%12==0 or done==len(specs):print(f'Tier{tier}: {done}/{len(specs)} complete; last {result["job_id"]}',flush=True)
   checkpoint_json(BASE/'CAMPAIGN_PROGRESS.json',dict(tier=tier,round_completed=done,round_jobs=len(specs),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
 except BaseException:
  for f in futures:f.cancel()
  executor.shutdown(wait=True,cancel_futures=True);raise
 executor.shutdown(wait=True)
 assert all(verify_result(ROOT/s['folder'],s) is not None for s in specs)
 immutable_json(BASE/f'round_{tier}_EXECUTION_COMPLETE.json',dict(tier=tier,jobs=len(specs),job_config_sha256={s['job_id']:object_hash(s) for s in specs}))
def assess_all(population,specs,tier):
 output=[]
 for i,p in enumerate(population,1):
  x=assess_folder_pairs(p['alias'],p['mof_id'],specs);output.append(x)
  if i%40==0:print(f'Tier{tier} assessment {i}/238',flush=True)
 immutable_json(BASE/f'aggregation/tier_{tier}_assessment.json',output);return output
def main():
 assert json.loads((BASE/'preflight/PREFLIGHT.json').read_text())['status']=='PASS'
 population=json.loads((BASE/'FROZEN_POPULATION.json').read_text());models=json.loads((BASE/'MODEL_CONFIG_INDEX.json').read_text());specs=json.loads((BASE/'INITIAL_JOB_MANIFEST.json').read_text());assert len(population)==238 and len(specs)==1428
 # This resumed authorization is initial-only. No extension can be materialized
 # or launched by this command, even if an initial precision flag is raised.
 run_round(specs,3);assessment=assess_all(population,specs,3)
 immutable_json(BASE/'INITIAL_ASSESSMENT.json',assessment)
 immutable_json(BASE/'INITIAL_COHORT_VALIDATED.json',dict(status='COMPLETE_AND_VALIDATED',initial_jobs=1428,frameworks=238,precision_pass=sum(x['precision_pass'] for x in assessment),unresolved=[dict(alias=x['alias'],mof_id=x['mof_id'],reasons=x['failure_reasons']) for x in assessment if not x['precision_pass']],assessment_sha256=sha(BASE/'INITIAL_ASSESSMENT.json'),extensions_launched=0))
 print('Initial cohort complete and validated; zero adaptive extensions launched.',flush=True)
 return
 for tier in [3,6,9,12]:
  if tier==3:roundspecs=specs
  else:
   prior=json.loads((BASE/f'aggregation/tier_{tier-3}_assessment.json').read_text());failed={x['alias'] for x in prior if not x['precision_pass']}
   if not failed:break
   roundspecs=[]
   for model in models:
    if model['alias'] in failed:
     for label in RULES['seed_labels'][tier-3:tier]:roundspecs.append(materialize(model,label,tier))
   immutable_json(BASE/f'round_{tier}_REGISTERED_EXTENSION.json',dict(tier=tier,triggered_frameworks=sorted(failed),prior_assessment_sha256=sha(BASE/f'aggregation/tier_{tier-3}_assessment.json'),rules_sha256=object_hash(RULES),specs=roundspecs));specs+=roundspecs
  run_round(roundspecs,tier);assessment=assess_all(population,specs,tier)
  print(f'Tier{tier}: precision pass{sum(x["precision_pass"] for x in assessment)}/238',flush=True)
 # No new jobs beyond12; failed precision remains an explicit final result.
 immutable_json(BASE/'FINAL_ALL_JOB_MANIFEST.json',specs);immutable_json(BASE/'FINAL_ASSESSMENT.json',assessment)
 immutable_json(BASE/'CAMPAIGN_COMPLETE.json',dict(status='COMPLETE',frameworks=238,jobs=len(specs),maximum_seed_tier=max(s['seed_tier'] for s in specs),precision_pass=sum(x['precision_pass'] for x in assessment),unresolved=[dict(alias=x['alias'],mof_id=x['mof_id'],reasons=x['failure_reasons']) for x in assessment if not x['precision_pass']],initial_jobs=1428,no_RASPA=True))
 print('Corrected WCA campaign complete. No downstream fit or figure generation.',flush=True)
if __name__=='__main__':
 with JobLock(BASE/'CAMPAIGN.lock'):main()
