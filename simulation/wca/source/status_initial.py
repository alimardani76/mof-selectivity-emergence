"""Read-only initial-population status; never schedules or modifies jobs."""
from pathlib import Path
import json,datetime
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
def status():
 specs=json.loads((BASE/'INITIAL_JOB_MANIFEST.json').read_text());completed=0;pending=0;in_progress=[];committed=0;counts={}
 for spec in specs:
  folder=ROOT/spec['folder'];result=folder/'result.json';checkpoint=folder/'checkpoint.json'
  if result.exists():
   r=json.loads(result.read_text());assert r['status']=='COMPLETE' and r['attempts']==1000000;completed+=1;committed+=1000000;counts[spec['alias']]=counts.get(spec['alias'],0)+1
  elif checkpoint.exists():
   cp=json.loads(checkpoint.read_text());committed+=cp['next_attempt'];in_progress.append(dict(job_id=spec['job_id'],committed_attempts=cp['next_attempt']))
  else:pending+=1
 return dict(observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),preflight=json.loads((BASE/'preflight/PREFLIGHT.json').read_text())['status'],registered_initial_jobs=len(specs),completed=completed,checkpointed_in_progress=in_progress,pending=pending,committed_attempts=committed,complete_frameworks=sum(n==6 for n in counts.values()),initial_validated=(BASE/'INITIAL_COHORT_VALIDATED.json').exists(),extension_manifests=list(str(p.relative_to(BASE)) for p in BASE.glob('round_*_REGISTERED_EXTENSION.json')),extensions_launched=0,scientific_acceptance='PENDING_INITIAL_COHORT_COMPLETION')
if __name__=='__main__':print(json.dumps(status(),indent=2))
