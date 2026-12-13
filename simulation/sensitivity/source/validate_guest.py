"""Registered M002 alternative-parameter gate; no stochastic production occurs here."""
import os,sys,json,re,subprocess,csv
import numpy as np
from models import BASE,ROOT,P4,wca,dump,sha,TRAPPE
sys.path.insert(0,str(ROOT/'workflow'))
from replay_runtime import env
sys.path.insert(0,str(P4))
from run import NATIVE,native_env

def main():
    control=BASE/'control';control.mkdir(exist_ok=True)
    pose=np.load(P4/'traces/M002_s58101/poses.npy',mmap_mode='r')[:32]
    centers=np.asarray(pose[:,:3]);axes=np.asarray(pose[:,3:]);values=dict(positions=centers,axes=axes)
    deck=[];references={}
    for gas in ['CO2','N2']:
        m=wca('M002',gas);values[gas+'_cell']=m.H.copy();references[gas]=m.energies(centers,axes)
        prefix=m.deck.split('molecule guest',1)[0]
        prefix=prefix.replace(f'read_data {gas}.data',f'read_data "{m.sources[gas+".data"].as_posix()}"')
        def coeff(z):
            i,j=map(int,z.group(1,2));return f'pair_coeff {i} {j} {m.eps[i,j]:.17g} {m.sigma[i,j]:.17g} {m.rc[i,j]:.17g}'
        prefix=re.sub(r'^pair_coeff (\d+) (\d+) .+$',coeff,prefix,flags=re.M)
        deck+=['clear',prefix,f'group framework id 1:{m.natoms}']
        for typ in m.site_types:deck.append(f'create_atoms {typ} single 0.1 0.1 0.1 units box remap yes')
        deck +=[f'group guest id {m.natoms+1}:{m.natoms+len(m.site_types)}','compute CROSS framework group/group guest pair yes kspace no','thermo 1','thermo_style custom step c_CROSS','thermo_modify format float %.17g']
        for i,(center,axis) in enumerate(zip(centers,axes)):
            points=(center@m.inverse%1)@m.H+axis[None,:]*m.site_z[:,None]
            for k,p in enumerate(points):deck.append(f'set atom {m.natoms+k+1} x {p[0]:.17g} y {p[1]:.17g} z {p[2]:.17g}')
            deck+=['run 0',f'print "POSE gas={gas} index={i} E=$(c_CROSS:%.17g)"']
        # Same validated pair summation, now independently checking the native
        # 12A shifted LJ endpoint. These are deterministic energy checks only.
        m.rc[m.eps>0]=12.;m.maxcut=12.
        from wca_model import R_ANALYSIS
        values[gas+'_LJ_K']=m.energies(centers,axes)/R_ANALYSIS
    np.savez(control/'guest_fixed_poses.npz',**values)
    p=control/'guest_WCA_native.in';p.write_text('\n'.join(deck)+'\n',encoding='utf8')
    cmd=[str(ROOT/'runtime/lammps/bin/lmp.exe'),'-in',p.name,'-log','guest_WCA_native.log','-echo','both']
    with (control/'guest_WCA_stdout.txt').open('w') as o,(control/'guest_WCA_stderr.txt').open('w') as e:
        result=subprocess.run(cmd,cwd=control,env=env('LAMMPS'),stdout=o,stderr=e)
    assert result.returncode==0,(control/'guest_WCA_stderr.txt').read_text()
    text=(control/'guest_WCA_stdout.txt').read_text();native={(g,int(i)):float(v) for g,i,v in re.findall(r'^POSE gas=(CO2|N2) index=(\d+) E=(\S+)',text,re.M)}
    assert len(native)==64;rows=[]
    for gas in ['CO2','N2']:
        for i,reference in enumerate(references[gas]):
            value=native[gas,i];tol=max(1e-9,1e-11*abs(value));assert abs(reference-value)<=tol,(gas,i,reference,value)
            rows.append(dict(gas=gas,pose=i,WCA_kernel_kcal=float(reference),WCA_native_kcal=value,difference_kcal=float(reference-value),tolerance_kcal=tol))
        b=np.exp(-references[gas]/(.0019872067*298));assert np.any((b>1e-6)&(b<.999))
    dump(control/'guest_WCA_gate.json',dict(status='PASS',fixed_pose_comparisons=rows,command=cmd,deck_sha256=sha(p)))
    cmd=[str(NATIVE),str(BASE/'validate_guest_native.py')]
    with (control/'guest_native_stdout.txt').open('w') as o,(control/'guest_native_stderr.txt').open('w') as e:
        result=subprocess.run(cmd,cwd=ROOT,env=native_env(),stdout=o,stderr=e)
    assert result.returncode==0,(control/'guest_native_stderr.txt').read_text()
    assert json.loads((control/'guest_native_gate.json').read_text())['status']=='PASS'
    finish()

def finish():
    assert json.loads((BASE/'control/guest_WCA_gate.json').read_text())['status']=='PASS'
    assert json.loads((BASE/'control/guest_native_gate.json').read_text())['status']=='PASS'
    p=BASE/'protocol.json';x=json.loads(p.read_text());x['arms']['guest']['status']='VALIDATED';x['stage']='M002_GUEST_GATE_PASS_READY_FOR_PRODUCTION'
    x['guest_parameter_sources']=dict(doi='10.1002/aic.690470719',locator='Potoff & Siepmann, AIChE J47(2001)1676–1682, Table1 and Models text p1677',parameters=TRAPPE,local_bibliographic_pdf_download='Unavailable: mirror TLS EOF and RSC403; original primary paper read through web tool. Explicit source URLs retained in sources.json.')
    x['model_file_sha256']={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in (BASE/'models/guest').rglob('*.json')}
    x['validated_wca_kernel_sha256']=sha(ROOT/'work/phase1c_corrected_wca_20261114/scripts/wca_model.py')
    dump(p,x);print('PASS: both M002 guest energy gates;54 executable paired jobs,18 charge jobs BLOCKED')
if __name__=='__main__':main()
