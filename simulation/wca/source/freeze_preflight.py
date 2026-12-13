"""Mandatory preflight; preserve every attempt, stop on integrity failures."""
import os,sys,csv,json,re,math,shutil,datetime,traceback,subprocess,platform
from pathlib import Path
import numpy as np
from wca_model import Model,R,decode,quat_directions,T,R_ENGINE,R_ANALYSIS
from state_io import *
from production_worker import complete_job
from precision import RULES,assess_vectors
from campaign import materialize,writecsv,readcsv
B1=ROOT/'work/phase1b_wca_integrity_20261114';A=ROOT/'repo/review';CHECKS=[];INPUTS=[];HASH_CACHE={};ATTEMPT=None
GIT_EXPECTED={'repo/'+Path(x['path']).as_posix():x['sha256'] for x in readcsv(ROOT/'audit/BASELINE_FILE_HASHES.csv')}
def check(name,condition,details):
 CHECKS.append(dict(check=name,status='PASS' if condition else 'FAIL',details=details));assert condition,name+': '+str(details)
def verified(p,mapping):
 p=Path(p);rel=p.relative_to(ROOT).as_posix()
 if rel not in HASH_CACHE:HASH_CACHE[rel]=sha(p)
 if rel in GIT_EXPECTED:
  expected=GIT_EXPECTED[rel];basis='audit/BASELINE_FILE_HASHES.csv: frozen Git baseline SHA256'
 else:
  if rel.startswith('repo/'):
   tracked=subprocess.run(['git','ls-files','--error-unmatch',rel[5:]],cwd=ROOT/'repo',capture_output=True).returncode==0
   assert not tracked,'Tracked repository file lacks frozen expected SHA256: '+rel
  expected=mapping[rel]['destination_sha256'];basis='evidence/provenance/SOURCE_PATH_MAP.csv: recovered-evidence destination SHA256'
 check('SOURCE_HASH '+rel,HASH_CACHE[rel]==expected,basis+'; '+expected);INPUTS.append(dict(path=rel,sha256=HASH_CACHE[rel],expected_sha256=expected,expected_hash_source=basis));return dict(path=rel,sha256=HASH_CACHE[rel])
def fixture_checks():
 f=ATTEMPT/'recovery_fixture';f.mkdir();original=np.load(B1/'pilot/M002__CO2__s58101__isotropic_cumulative/insertion_weights.npz')['weights'][:20000].copy()
 spec=dict(alias='FIXTURE',mof_id='NO_NEW_FRAMEWORK',gas='CO2',seed_label=58101,rng_entropy=58101,stream_id='PREFLIGHT_SAVED_PILOT_FIXTURE',attempts=20000,phase='PREFLIGHT_FIXTURE')
 try:complete_job(f,spec,fixture=original,interrupt_after=10000)
 except InterruptedError:pass
 else:raise AssertionError('Interruption fixture did not interrupt')
 cp=json.loads((f/'checkpoint.json').read_text());check('Interrupted checkpoint committed',cp['next_attempt']==10000 and not (f/'result.json').exists(),'Resume boundary10000; no immutable result yet')
 status,res=complete_job(f,spec,fixture=original);arr=np.load(f/'weights.npy');check('Interrupted job exact recovery',status=='EXECUTED_COMPLETE' and np.array_equal(arr,original) and res['execution_attempts']==2,'Stored pilot20k weights unchanged after forced interruption and resume')
 before=sha(f/'result.json');status,_=complete_job(f,spec,fixture=original);check('Completed duplicate prevention',status=='SKIPPED_COMPLETED' and sha(f/'result.json')==before and len(list(f.glob('execution_attempt_*.json')))==2,'Completed result reused; zero additional sampling/execution attempts')
 rng=np.random.default_rng(58101);expected=[]
 for k in range(2):
  positions=rng.random((10000,3));directions=quat_directions(rng.random((10000,3)));expected.append(__import__('hashlib').sha256(positions.tobytes()+directions.tobytes()).hexdigest())
 check('RNG/checkpoint draw schedule',res['configuration_draw_hashes']==expected,'Exact Phase1B10k positions-then-quaternions order survives restart')
 code='import sys;sys.path.insert(0,sys.argv[1]);from state_io import JobLock\ntry:\n with JobLock(sys.argv[2]):pass\nexcept RuntimeError:sys.exit(23)\nsys.exit(0)'
 with JobLock(f/'duplicate_probe.lock'):
  child=subprocess.run([sys.executable,'-c',code,str(BASE/'scripts'),str(f/'duplicate_probe.lock')],capture_output=True,text=True,timeout=30)
 check('Concurrent duplicate lock',child.returncode==23,'OS byte lock rejects another process and releases after interruption')
 try:immutable_json(f/'result.json',dict(invalid_replacement=True))
 except AssertionError:blocked=True
 else:blocked=False
 check('Immutable completed record',blocked and sha(f/'result.json')==before,'No replacement of existing completed JSON')
 forbidden=ROOT/'evidence/PHASE1C_FORBIDDEN_PROBE.json'
 try:immutable_json(forbidden,dict(no_write=True))
 except AssertionError:blocked=True
 else:blocked=False
 check('Historical-write guard',blocked and not forbidden.exists(),'All result/checkpoint writes confined under Phase1C')
def pilot_aggregation_checks():
 prior=readcsv(A/'01B_WCA_CORRECTION_PILOT.csv');author={x['mof_id']:x for x in readcsv(ROOT/'repo/data/authoritative/mechanism_238_authoritative.csv')};observed=[]
 for alias in ['M002','M085','M211']:
  arrays={'CO2':[],'N2':[]};results={'CO2':[],'N2':[]}
  for g in ['CO2','N2']:
   for seed in [58101,58102,58103]:
    f=B1/'pilot'/f'{alias}__{g}__s{seed}__isotropic_cumulative';r=json.loads((f/'result.json').read_text());w=np.load(f/'insertion_weights.npz')['weights'];check(f'Existing pilot extraction {alias}/{g}/{seed}',len(w)==1000000 and abs(float(w.mean())-r['B_cumulative'])<2e-14,'Original Phase1B saved weights only; no simulation repeated');arrays[g].append(w);results[g].append(r)
  old=next(x for x in prior if x['record_type']=='FRAMEWORK_SELECTIVITY' and x['alias']==alias and x['protocol']=='isotropic_cumulative');v=assess_vectors(alias,old['mof_id'],arrays['CO2'],arrays['N2'],results)
  check(f'Existing pilot ratio aggregation {alias}',abs(v['lnS']-float(old['lnS_WCA']))<1e-12 and abs(v['SE_lnS_between_seed_paired']-float(old['SE_lnS_pooled_paired_delta_method']))<1e-12,'Gas arithmetic pooling and paired covariance reproduce old pilot records')
  observed.append(v)
 immutable_json(ATTEMPT/'EXISTING_PILOT_AGGREGATION.json',observed)
def freeze():
 old=json.loads((BASE/'preflight/PREFLIGHT.json').read_text()) if (BASE/'preflight/PREFLIGHT.json').exists() else None
 check('Authorized preflight retry',old is None or old['status']=='FAIL','User explicitly authorized orchestration repair and a complete rerun; all prior attempts retained')
 check('Frozen Git commit',subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'repo',text=True).strip()=='c08b243ac6f1faec33c50541ee3f4384b39718b0','Unchanged publication commit; expected hashes read without modification')
 original_kernel=B1/'scripts/wca_model.py';validation=json.loads((B1/'validation/VALIDATION.json').read_text());old_manifest={Path(x['file']).as_posix():x['sha256'] for x in readcsv(B1/'ARTIFACTS_SHA256.csv')}
 check('Kernel identity',sha(BASE/'scripts/wca_model.py')==sha(original_kernel)==validation['kernel_sha256'],'Byte-identical Phase1B scientific module')
 vp=B1/'validation/fixed_pose_energy_validation.csv';vr=readcsv(vp);check('Existing336 energy validations',sha(vp)==old_manifest[vp.relative_to(ROOT).as_posix()] and len(vr)==336 and all(x['passed']=='True' and float(x['absolute_difference'])<=float(x['tolerance']) and float(x['B_difference'])<=1e-10 for x in vr),'Read existing passed records and hashes; no energy validation rerun')
 mapping={Path(x['workspace_path']).as_posix():x for x in readcsv(ROOT/'evidence/provenance/SOURCE_PATH_MAP.csv')};panel=readcsv(ROOT/'evidence/provenance/final_panel.csv');authp=ROOT/'repo/data/authoritative/mechanism_238_authoritative.csv';author=readcsv(authp);ids={x['mof_id'] for x in author};pop=[dict(alias=f"M{int(x['panel_index']):03d}",panel_index=int(x['panel_index']),mof_id=x['mof_id'],charged_cif_filename=x['charged_cif_filename']) for x in panel if x['mof_id'] in ids]
 check('Frozen238 population',len(ids)==len(pop)==238 and len({x['alias'] for x in pop})==238,'Use only original authoritative retained IDs')
 check('Historical exclusions',all(x['alias'] not in ['M081','M189'] for x in pop),'M081/M189 remain excluded, no replacement structures')
 immutable_json(BASE/'FROZEN_POPULATION.json',pop);immutable_json(BASE/'FROZEN_RULES.json',RULES)
 guest={g:json.loads((ROOT/f'repo/docs/model_provenance/{g}.json').read_text()) for g in ['CO2','N2']};guesthash={g:verified(ROOT/f'repo/docs/model_provenance/{g}.json',mapping) for g in ['CO2','N2']}
 verified(authp,mapping);verified(ROOT/'repo/docs/model_provenance/uff_framework_registry.csv',mapping)
 models=[];audit=[];byid={x['mof_id']:x for x in panel}
 for i,p in enumerate(pop,1):
  cif=ROOT/'evidence/structures'/p['charged_cif_filename'];cifhash=verified(cif,mapping);text=decode(cif);row=byid[p['mof_id']];reps=np.array([int(row[k]) for k in ['rep_a','rep_b','rep_c']]);get=lambda k:float(re.search(r'^'+re.escape(k)+r'\s+(\S+)',text,re.M)[1]);a,b,c=[get('_cell_length_'+k) for k in 'abc'];al,be,ga=np.radians([get('_cell_angle_'+k) for k in ['alpha','beta','gamma']]);lx=a;xy=b*np.cos(ga);xz=c*np.cos(be);ly=np.sqrt(b*b-xy*xy);yz=(b*c*np.cos(al)-xy*xz)/ly;lz=np.sqrt(c*c-xz*xz-yz*yz);H=np.array([[lx,0,0],[xy,ly,0],[xz,yz,lz]])*reps[:,None]
  for gas in ['CO2','N2']:
   m=Model(p['alias'],gas);sourcehash={n:verified(ROOT/x['path'],mapping) for n,x in m.source_hashes.items()};check(f'Cell {p["alias"]}/{gas}',np.max(abs(m.H-H))<1e-9 and m.natoms==int(row['replicated_atom_site_rows']),'Original CIF replication and preserved data cell/atom count agree')
   height=1/np.linalg.norm(m.inverse,axis=0);bound=float((m.maxcut+max(abs(m.site_z)))*np.linalg.norm(m.inverse,axis=0).max());check(f'Periodic images {p["alias"]}/{gas}',min(height)>=24-1e-8 and bound<1,'Original periodic cell satisfies required neighbor support; no image approximation')
   ffp=R.project(f'distribution/ARCMOF_MECH_V1_PC2/templates/{p["alias"]}/lj_only/force_field.json');ffhash=verified(ffp,mapping);ff=json.loads(decode(ffp));check(f'Original force field {p["alias"]}/{gas}',ff['MixingRule']=='Lorentz-Berthelot' and ff['TruncationMethod']=='shifted' and ff['CutOffVDW']==12 and ff['TailCorrections'] is False and all(x['charge']==0 for x in ff['PseudoAtoms']),'Original LJ-only source with all charges disabled')
   ps={x['name']:x for x in ff['PseudoAtoms']};si={x['name']:x for x in ff['SelfInteractions']};ep={}
   for name,v in ps.items():
    if v.get('framework'):
     pars=tuple(si[name]['parameters']);ep.setdefault(v['element'],set()).add(pars)
   check(f'Element registry {p["alias"]}/{gas}',all(len(v)==1 for v in ep.values()),'Element-level original source parameters are unambiguous')
   masses=decode(m.sources[gas+'.data']).split('Masses',1)[1].split('Atoms',1)[0];typenames={int(z[0]):z[1] for z in re.findall(r'^\s*(\d+)\s+\S+\s+#\s+(\S+)',masses,re.M)};pars={k:(next(iter(ep[v])) if v in ep else tuple(si[v]['parameters'])) for k,v in typenames.items()};maxerr=0.
   for it in range(1,m.ntypes+1):
    for jt in range(it,m.ntypes+1):
     ei,ss=pars[it];ej,tt=pars[jt];expected=np.array([math.sqrt(ei*ej)*R_ANALYSIS,(ss+tt)/2,2**(1/6)*(ss+tt)/2]);actual=np.array([m.eps[it,jt],m.sigma[it,jt],m.rc[it,jt]]);err=np.max(abs(actual-expected)/(1+abs(expected)));maxerr=max(maxerr,float(err))
   check(f'Pair definitions {p["alias"]}/{gas}',maxerr<1e-10,'Explicit original epsilon/sigma/cutoff vs original LJ source;12-significant-digit generation tolerance1e-10 scaled')
   expectedcoords=np.array([v for name,v in guest[gas]['pseudoAtoms'] if not (ps[name]['mass']==0 and si[name]['type']=='none')]);check(f'Guest geometry {p["alias"]}/{gas}',np.array_equal(m.site_coords,expectedcoords) and 'pair_modify shift yes' in m.deck and 'boundary p p p' in m.deck and ' 298.0 mol guest' in m.deck,'Exact rigid geometry, shift, boundary and insertion temperature')
   charges=decode(m.sources[gas+'.mol']).split('Charges',1)[1];check(f'Guest zero charges {p["alias"]}/{gas}',all(float(l.split()[1])==0 for l in charges.splitlines() if l.strip()),'No electrostatic guest interaction')
   model=dict(alias=p['alias'],panel_index=p['panel_index'],mof_id=p['mof_id'],gas=gas,cif=cifhash,guest_definition=guesthash[gas],force_field=ffhash,model_sources=m.source_hashes,cell_H=m.H.tolist(),replication=reps.tolist(),atom_count=m.natoms,periodic_image_support_bound=bound,max_scaled_parameter_difference=maxerr,kernel_sha256=validation['kernel_sha256']);path=BASE/'configs'/f'{p["alias"]}_{gas}.json';immutable_json(path,model);models.append(dict(**p,gas=gas,config_file=str(path.relative_to(ROOT)),config_sha256=sha(path),kernel_sha256=validation['kernel_sha256']));audit.append(dict(alias=p['alias'],mof_id=p['mof_id'],gas=gas,cif_sha256=cifhash['sha256'],model_config_sha256=sha(path),pair_error=maxerr,periodic_bound=bound,status='PASS'))
  if i%30==0:print(f'Model/CIF preflight {i}/238',flush=True)
 immutable_json(BASE/'MODEL_CONFIG_INDEX.json',models);writecsv(BASE/'preflight/MODEL_CHECKS.csv',audit);writecsv(BASE/'preflight/INPUT_HASH_VERIFICATION.csv',INPUTS)
 specs=[materialize(m,label,3) for m in models for label in [58101,58102,58103]];check('Complete1428 job manifest',len(specs)==1428 and len({s['job_id'] for s in specs})==1428,'No missing or duplicate job keys')
 check('714 independent paired streams',len({s['stream_id'] for s in specs})==714 and len({s['rng_initial_state_sha256'] for s in specs})==714,'Two gases share each unique framework/replicate PCG64 state;714 different initial states')
 for s in specs:check('Output confinement '+s['job_id'],(ROOT/s['folder']).resolve().is_relative_to(BASE/'jobs'),'No historical output path')
 immutable_json(BASE/'INITIAL_JOB_MANIFEST.json',specs)
 manifest=[dict(job_id=s['job_id'],alias=s['alias'],mof_id=s['mof_id'],gas=s['gas'],seed_label=s['seed_label'],attempts=1000000,initial_tier=3,rng='PCG64',rng_entropy=json.dumps(s['rng_entropy']),stream_id=s['stream_id'],rng_initial_state_sha256=s['rng_initial_state_sha256'],paired_gas_configuration=True,model_config=s['model_config_file'],model_config_sha256=s['model_config_sha256'],kernel_sha256=s['kernel_sha256'],rules_sha256=s['rules_sha256'],job_config=str((ROOT/s['folder']/'job_spec.json').relative_to(ROOT)),job_config_sha256=object_hash(s),output_folder=s['folder']) for s in specs];writecsv(BASE/'FROZEN_PRODUCTION_MANIFEST.csv',manifest)
 pilot_aggregation_checks();fixture_checks()
 # The fixtures do not enter scientific manifests or production counts.
 check('No production execution during preflight',not list((BASE/'jobs').rglob('execution_attempt_*.json')),'No1428 production job launched before all checks pass')
 free=shutil.disk_usage(ROOT).free;check('Disk capacity',free>60*2**30,'Initial weights11.4GB; registered12-seed ceiling45.7GB, plus metadata; >60GiB free')
 import ctypes
 class MemoryStatus(ctypes.Structure):
  _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total',ctypes.c_ulonglong),('available',ctypes.c_ulonglong),('page_total',ctypes.c_ulonglong),('page_available',ctypes.c_ulonglong),('virtual_total',ctypes.c_ulonglong),('virtual_available',ctypes.c_ulonglong),('extended',ctypes.c_ulonglong)]
 mem=MemoryStatus();mem.length=ctypes.sizeof(mem);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
 check('Memory and CPU concurrency',mem.available>2*2**30 and os.cpu_count()>=4,f'Available RAM={mem.available} bytes; four single-thread workers and >=1GiB reserve; logical CPUs={os.cpu_count()}')
 code={str(p.relative_to(ROOT)):sha(p) for p in (BASE/'scripts').glob('*.py') if p.name in ['wca_model.py','state_io.py','production_worker.py','precision.py','campaign.py','freeze_preflight.py']}
 immutable_json(BASE/'FROZEN_EXECUTION.json',dict(preflight_required=True,code_sha256=code,kernel_sha256=validation['kernel_sha256'],rules_sha256=object_hash(RULES),validation_file=str((B1/'validation/VALIDATION.json').relative_to(ROOT)),validation_sha256=sha(B1/'validation/VALIDATION.json'),population_sha256=sha(BASE/'FROZEN_POPULATION.json'),initial_manifest_sha256=sha(BASE/'INITIAL_JOB_MANIFEST.json'),concurrency=4,threads_per_worker=1,proposed_initial_wall_hours='Approximately3-5h based on Phase1B job timings; hardware/load dependent',estimated_initial_raw_weight_GB=11.424,estimated_ceiling_raw_weight_GB=45.696,resource_policy='Four workers, single scientific-library threads; no algorithmic optimization or shortened budgets',python=sys.version,platform=platform.platform()))
 write_protocol(code)
 decision=dict(status='PASS',checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=len(CHECKS),failed=0,initial_jobs=1428,frameworks=238,CIFs_verified=238,gas_model_configs_verified=476,energy_validation_rechecked=336,precision_rules_sha256=object_hash(RULES),frozen_execution_sha256=sha(BASE/'FROZEN_EXECUTION.json'),attempt_directory=str(ATTEMPT.relative_to(ROOT)),initial_only=True,adaptive_launch_requires_initial_validation=True)
 immutable_json(ATTEMPT/'PREFLIGHT.json',decision);writecsv(ATTEMPT/'CHECKS.csv',CHECKS);checkpoint_json(BASE/'preflight/PREFLIGHT.json',decision);writecsv(BASE/'preflight/CHECKS.csv',CHECKS)
 shutil.copyfile(BASE/'FROZEN_PRODUCTION_MANIFEST.csv',A/'01C_FROZEN_PRODUCTION_MANIFEST.csv')
 print('PREFLIGHT PASS. Population has not yet launched.',flush=True)
def write_protocol(code):
 text=f'''# Phase1C corrected WCA protocol — frozen before production

Authority: Phase1B correction gate; M17-M18,M21,S02,S04,U11,U14. Original238 retained identifiers only; M081/M189 remain historical RASPA exclusions. Original structures, LJ parameters, molecular geometries,298K, pair cutoffs/shift and periodic cells are unchanged; all electrostatics off. No RASPA, model refit, final figure/manuscript edit or Phase2 work is authorized.

Scientific kernel is byte-identical Phase1B wca_model.py, SHA2567f32df788cc05a02d1e4ae556f7c4634ba2f91eb91d37246673f191bc45854e0. Existing336 native fixed-pose validation records and their hashes were rechecked, not rerun. Full population input/model/cell/explicit-pair checks are under work/phase1c_corrected_wca_20261114/preflight. The original-input snapshot and dependency limitations remain separate historical facts.

Initial design:238 x2 gases x3 independently seeded replicates x1,000,000 cumulative attempts =1428 jobs. Initial seed labels58101-58103 are labels only. Actual stream is PCG64 initialized by NumPy SeedSequence([20261114,panel_index,seed_label]); each framework/replicate has a distinct recorded stream identity and initial-state digest. Gases within a framework/replicate share that stream and the exact10k-chunk positions-then-quaternion draw schedule. No random draw depends on energy, geometry or gas, supporting paired covariance. These streams differ from historical LAMMPS RanPark and Phase1B PCG64(seed_label).

Use the unchanged uniform-quaternion factory and original exact periodic shifted-pair sum. All attempted weights contribute, including zero weights. Save raw1e6 weights,2000 batches of500,100 blocks of10000, per-seed sums/squares, weight-concentration ESS and250k/500k/750k/1m prefixes. B is dimensionless; native beta uses R=.0019872067 kcal/mol/K. Original-analysis R=.00198720425864083 is recorded separately; no silent unit conversion or absolute Henry normalization is introduced.

Primary historical-comparability criterion: SE(lnS)<=0.10. Registered SE is max(between-seed paired delta SE, paired within500-batch MCSE, paired within10k-block MCSE, paired raw-weight MCSE). Full CO2/N2 covariance is retained. Report independent-seed and within-run estimates separately; do not treat1e6 insertions or blocks as additional independent simulations.

Additional frozen precision/convergence guards: pooled weight-concentration ESS>=1000 per gas; positive finite pooled factors; disjoint-half gas-factor and lnS stationarity differences<=4.5 times their within-half paired10k-block SE. Guards are diagnostics under Monte Carlo assumptions, not proof of physical model validity. This high-threshold stationarity check avoids interpreting ordinary prefix noise as failure. A95% interval uses lnS +/- t(n_seeds-1)*registered_SE. Sign resolution is reported and is NOT a stopping or extension target.

Complete the entire1428 initial cohort before evaluating any adaptation. For any framework failing a registered guard, add3 seeds/gas to6, then9, then12. Both gases extend together. Labels58104-58112 are predeclared distinct PCG64 streams with the same entropy formula. No frame exceeds12. No early stop or selection based on old-value agreement/sign. Precision failures at12 remain unresolved and yield PARTIAL. Frozen rules JSON is the executable specification.

Restart wrapper checkpoints each10k chunk with RNG state, configuration-draw hash and weight hash. Committed chunks are validated on recovery. Uncommitted work after an external interruption can be replayed from the last saved RNG state without adding unique samples; it is not new sampling. OS-released per-job/global locks prevent concurrent duplication. Existing completed results are hash verified and skipped; atomic no-replacement links create one immutable completed record. Output paths are confined to the dedicated Phase1C directory. Preflight tested forced interruption/recovery, cross-process locks, immutable duplicate completion and historical-write rejection using stored pilot/synthetic fixtures, not new molecular simulations.

Existing M002/M085/M211 corrected pilot extraction/aggregation was checked against saved weights/results. Their pilot outputs are validation fixtures, not substitutes for any of the1428 new jobs. Preflight failure stops execution with FAIL. No population launch occurs until PREFLIGHT.json=PASS and all frozen code hashes match.

Computational plan: four workers, one thread each, unchanged10k memory chunks; no sampling optimization. Raw weights approximately11.4GB initial,45.7GB maximum12-seed ceiling; available disk checked above60GiB. Runtime estimated3-5h initial from existing timings, load dependent. Checkpoints permit continuation without repeating completed work. Corrected population files are new review/work artifacts; original authoritative table is never overwritten.

Initial manifest:01C_FROZEN_PRODUCTION_MANIFEST.csv (1428 rows), immutable job JSONs and INITIAL_JOB_MANIFEST.json. Conditional extension manifests are frozen separately under work only when their registered triggers are met. Rules SHA256:{object_hash(RULES)}. Code identities:\n'''
 text+='\n'.join('- '+p+': '+h for p,h in code.items())+'\n'
 (BASE/'FROZEN_PROTOCOL.md').write_text(text,encoding='utf8')
def main():
 global ATTEMPT
 n=2
 while (BASE/f'preflight/attempt_{n:03d}').exists():n+=1
 ATTEMPT=BASE/f'preflight/attempt_{n:03d}';ATTEMPT.mkdir()
 shutil.copyfile(Path(__file__),ATTEMPT/'freeze_preflight.py');immutable_json(ATTEMPT/'START.json',dict(start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),authorized_retry=True,source_sha256=sha(Path(__file__))))
 try:freeze()
 except BaseException as e:
  details=traceback.format_exc();(ATTEMPT/'FAILURE.txt').write_text(details,encoding='utf8');writecsv(ATTEMPT/'CHECKS.csv',CHECKS or [dict(check='PREFLIGHT_IMPLEMENTATION',status='FAIL',details=str(e))]);checkpoint_json(BASE/'preflight/PREFLIGHT.json',dict(status='FAIL',error=str(e),population_launch_forbidden=True,attempt_directory=str(ATTEMPT.relative_to(ROOT))));raise
if __name__=='__main__':main()
