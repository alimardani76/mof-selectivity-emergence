"""Only the registered EQeq and coherent TraPPE pair; frozen scientific inputs stay read-only."""
from pathlib import Path
import sys,json,csv,hashlib,copy,re,os,importlib.metadata
import numpy as np
ROOT=Path(__file__).resolve().parents[2];BASE=Path(__file__).resolve().parent
P4=ROOT/'work/phase4_interaction_switching_20261114'
sys.path.insert(0,str(P4))
import backend as original_backend
PATHS=original_backend.Paths()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf8')
def source(alias,mode,name):return PATHS.project(f'distribution/ARCMOF_MECH_V1_PC2/templates/{alias}/{mode}/{name}')
TRAPPE={'C_co2':dict(epsilon_K=27.,sigma_A=2.80,charge_e=.700,z_A=0.),
        'O_co2':dict(epsilon_K=79.,sigma_A=3.05,charge_e=-.350,z_A=1.16),
        'N_n2':dict(epsilon_K=36.,sigma_A=3.31,charge_e=-.482,z_A=.55),
        'N_com':dict(epsilon_K=0.,sigma_A=0.,charge_e=.964,z_A=0.)}

def build():
    import openbabel
    os.environ['BABEL_DATADIR']=str(Path(openbabel.__file__).parent/'bin/data')
    from openbabel import openbabel as ob
    protocol=json.loads((BASE/'protocol.json').read_text());records=[];facts=[]
    data=Path(openbabel.__file__).parent/'bin/data/eqeqIonizations.txt'
    (BASE/'sources').mkdir(exist_ok=True)
    (BASE/'sources/eqeqIonizations_used.txt').write_bytes(data.read_bytes())
    binary=list(Path(openbabel.__file__).parent.glob('_openbabel*.pyd'));assert len(binary)==1
    for a in protocol['panel']:
        sim=json.loads(source(a,'full','simulation_base.json').read_text());name=sim['Systems'][0]['Name']
        cif=source(a,'full',name+'.cif');ff=json.loads(source(a,'full','force_field.json').read_text())
        labels=[p for p in ff['PseudoAtoms'] if p['framework']]
        conv=ob.OBConversion();assert conv.SetInFormat('cif');conv.AddOption('b',ob.OBConversion.INOPTIONS)
        mol=ob.OBMol();assert conv.ReadFile(mol,str(cif));assert mol.HasData(ob.UnitCell)
        cell=ob.toUnitCell(mol.GetData(ob.UnitCell));assert mol.NumAtoms()==len(labels)
        # Authenticate source row order and Cartesian positions; do not infer chemistry.
        atoms=[]
        for line in cif.read_text().splitlines():
            z=line.split()
            if len(z)==6 and z[1] in {p['name'] for p in labels}:
                atoms.append((z[0],z[1],np.array(list(map(float,z[2:5])))))
        assert len(atoms)==len(labels)
        vs=cell.GetCellVectors();H=np.array([[v.GetX(),v.GetY(),v.GetZ()] for v in vs])
        for i,(element,label,frac) in enumerate(atoms):
            atom=mol.GetAtom(i+1);assert ob.GetSymbol(atom.GetAtomicNum())==element
            assert labels[i]['name']==label
            pos=np.array([atom.GetX(),atom.GetY(),atom.GetZ()]);assert np.max(abs(pos-frac@H))<2e-8
        method=ob.OBChargeModel.FindType('eqeq');assert method and method.ComputeCharges(mol)
        q=np.array(method.GetPartialCharges());assert len(q)==len(labels) and np.isfinite(q).all()
        # Raw native float-solver charges are retained; no neutrality repair.
        assert abs(q.sum())<1e-4,(a,'EQeq neutrality mismatch',q.sum())
        copy_mol=ob.OBMol(mol)
        for atom in ob.OBMolAtomIter(copy_mol):atom.SetVector(atom.GetX()+.713,atom.GetY()-.427,atom.GetZ()+.191)
        again=ob.OBChargeModel.FindType('eqeq');assert again.ComputeCharges(copy_mol)
        diff=float(np.max(abs(q-np.array(again.GetPartialCharges()))))
        assert diff<1e-4,(a,'EQeq origin stability',diff)
        facts.append(dict(alias=a,cif=str(cif.relative_to(ROOT)),cif_sha256=sha(cif),atom_count=len(q),
            charge_sum_e=float(q.sum()),min_e=float(q.min()),max_e=float(q.max()),periodic_cell=True,
            translated_origin_max_charge_difference_e=diff,no_charge_renormalization=True))
        for (element,label,_),value,old in zip(atoms,q,labels):
            records.append(dict(model='OpenBabel_periodic_EQeq',alias=a,site=label,element=element,
                charge_e=float(value),baseline_charge_e=old['charge'],source='Open Babel EQeq + sources/eqeqIonizations_used.txt'))
        chargeff=copy.deepcopy(ff)
        for p,value in zip([p for p in chargeff['PseudoAtoms'] if p['framework']],q):p['charge']=float(value);p['source']='Open Babel periodic EQeq 3.1.1.22; unmodified native float-solver output'
        assert chargeff['SelfInteractions']==ff['SelfInteractions']
        assert [p for p in chargeff['PseudoAtoms'] if not p['framework']]==[p for p in ff['PseudoAtoms'] if not p['framework']]
        dump(BASE/f'models/charge/{a}/full/force_field.json',chargeff)
        for mode in ['full','lj_only']:
            old=json.loads(source(a,mode,'force_field.json').read_text());alt=copy.deepcopy(old)
            for p in alt['PseudoAtoms']:
                if not p['framework']:
                    p['charge']=TRAPPE[p['name']]['charge_e'] if mode=='full' else 0.
                    p['source']='Potoff & Siepmann (2001), DOI10.1002/aic.690470719, coherent TraPPE pair'
            for p in alt['SelfInteractions']:
                if p['name'] in TRAPPE and p['type']!='none':
                    t=TRAPPE[p['name']];p['parameters']=[t['epsilon_K'],t['sigma_A']];p['source']='Potoff & Siepmann 2001 Table1'
            assert [p for p in alt['PseudoAtoms'] if p['framework']]==[p for p in old['PseudoAtoms'] if p['framework']]
            dump(BASE/f'models/guest/{a}/{mode}/force_field.json',alt)
    for gas in ['CO2','N2']:
        old=PATHS.project(f'distribution/ARCMOF_MECH_V1_PC2/shared/{gas}.json');g=json.loads(old.read_text())
        for typ,pos in g['pseudoAtoms']:
            if typ=='O_co2':pos[2]=1.16 if pos[2]>0 else -1.16
        dump(BASE/f'models/guest/{gas}.json',g)
    for site,p in TRAPPE.items():records.append(dict(model='Potoff_Siepmann_TraPPE_pair',alias='ALL_SIX',site=site,**p,source='https://doi.org/10.1002/aic.690470719; Table1 and rigid geometry in text'))
    with (ROOT/'repo/review/05_MODEL_PARAMETERS.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)));w.writeheader();w.writerows(records)
    dump(BASE/'model_preparation.json',dict(status='PARAMETERS_PREPARED_NOT_YET_ENERGY_VALIDATED',eqeq=dict(package_version=importlib.metadata.version('openbabel-wheel'),compiled_version=ob.OBReleaseVersion(),
        python_extension=str(binary[0]),python_extension_sha256=sha(binary[0]),ionization_file=str(data),ionization_sha256=sha(data),
        settings=dict(periodic_Ewald=True,lambda_screening=1.2,hydrogen_affinity_eV=-2.,eta=50.,min_supercell_dimension_A=150.,charge_centers='Installed eqeqIonizations.txt; unchanged',linear_solver='Native Eigen float column-pivoted QR',total_charge_constraint=0)),
        structures=facts,guest_parameters=TRAPPE,routine_repair='Initial Open Babel probe could not locate packaged data. Set process-local BABEL_DATADIR to the installed package bin/data; no scientific parameters changed.'))
    print(json.dumps(facts,indent=2))

def native(arm):
    ns=original_backend.load()
    class AlternativePaths:
        def project(self,relative):
            match=re.fullmatch(r'distribution/ARCMOF_MECH_V1_PC2/templates/(M\d+)/(full|lj_only)/force_field.json',relative)
            if match:
                a,mode=match.groups();p=BASE/f'models/{arm}/{a}/{mode}/force_field.json'
                if p.exists():return p
            if arm=='guest' and relative.startswith('distribution/ARCMOF_MECH_V1_PC2/shared/'):
                return BASE/'models/guest'/Path(relative).name
            return PATHS.project(relative)
    ns['RESOLVER']=AlternativePaths()
    return ns

def wca(alias,gas):
    sys.path.insert(0,str(ROOT/'work/phase1c_corrected_wca_20261114/scripts'))
    from wca_model import Model,R_ANALYSIS
    m=Model(alias,gas);old_eps=m.eps.copy();old_sigma=m.sigma.copy()
    sites=['O_co2','C_co2','O_co2'] if gas=='CO2' else ['N_n2','N_n2']
    assert len(sites)==len(m.site_types)
    for typ,site in set(zip(m.site_types,sites)):
        p=TRAPPE[site];e=p['epsilon_K']*R_ANALYSIS
        for j in range(1,m.ntypes+1):
            m.eps[typ,j]=m.eps[j,typ]=math_sqrt(e*old_eps[j,j])
            m.sigma[typ,j]=m.sigma[j,typ]=(p['sigma_A']+old_sigma[j,j])/2
            m.rc[typ,j]=m.rc[j,typ]=2**(1/6)*m.sigma[typ,j]
        m.site_z[m.site_types==typ]=np.sign(m.site_z[m.site_types==typ])*p['z_A']
    # Guest diagonal/cross records are unused for host-guest energies, but keep
    # them coherent too. Original host pairs and the validated kernel are untouched.
    for ti,si in set(zip(m.site_types,sites)):
        for tj,sj in set(zip(m.site_types,sites)):
            pi,pj=TRAPPE[si],TRAPPE[sj]
            m.eps[ti,tj]=math_sqrt(pi['epsilon_K']*pj['epsilon_K'])*R_ANALYSIS
            m.sigma[ti,tj]=(pi['sigma_A']+pj['sigma_A'])/2;m.rc[ti,tj]=2**(1/6)*m.sigma[ti,tj]
    m.maxcut=float(m.rc.max());return m

def math_sqrt(x):return float(np.sqrt(x))
if __name__=='__main__':build()
