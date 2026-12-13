"""M002-only periodic-representation gate of installed EQeq; no charges are repaired."""
import os,json,sys
from pathlib import Path
import numpy as np,openbabel
from models import BASE,PATHS,source,sha,dump
os.environ['BABEL_DATADIR']=str(Path(openbabel.__file__).parent/'bin/data')
from openbabel import openbabel as ob

def main():
    sim=json.loads(source('M002','full','simulation_base.json').read_text());p=source('M002','full',sim['Systems'][0]['Name']+'.cif')
    cv=ob.OBConversion();assert cv.SetInFormat('cif');cv.AddOption('b',ob.OBConversion.INOPTIONS)
    m=ob.OBMol();assert cv.ReadFile(m,str(p));assert m.HasData(ob.UnitCell)
    uc=ob.toUnitCell(m.GetData(ob.UnitCell));H=np.array([[v.GetX(),v.GetY(),v.GetZ()] for v in uc.GetCellVectors()])
    ch=ob.OBChargeModel.FindType('eqeq');assert ch.ComputeCharges(m);q=np.array(ch.GetPartialCharges())
    equivalent=ob.OBMol(m);atom=equivalent.GetAtom(1);d=H[1];atom.SetVector(atom.GetX()+d[0],atom.GetY()+d[1],atom.GetZ()+d[2])
    assert ch.ComputeCharges(equivalent);other=np.array(ch.GetPartialCharges());difference=float(abs(q-other).max())
    record=dict(status='BLOCKED',framework='M002',test='Move one atom by the original b lattice vector; periodic structure is identical',
        baseline_charges_e=q.tolist(),equivalent_image_charges_e=other.tolist(),max_difference_e=difference,
        atom1_original_e=float(q[0]),atom1_equivalent_image_e=float(other[0]),cell_vector_rows_A=H.tolist(),
        cif_sha256=sha(p),reason='Installed periodic EQeq fails equivalent-image invariance by 0.0601507574 e; no authenticated correction of this implementation is available in this scope. Native algorithm is not modified. No full-state jobs run for this arm.',
        suspect_source='Open Babel3.1.1 src/charges/eqeq.cpp lines124,137,221; row-vector cell versus matrix-vector image convention. Root-cause attribution is not required for observed failure.',
        routine_environment_repair='Process-local BABEL_DATADIR points to packaged bin/data; no parameter changes.')
    assert difference>.05 # Record the observed large mismatch, not an acceptance threshold.
    wrapped=ob.OBMol(m)
    for atom in ob.OBMolAtomIter(wrapped):
        xyz=np.array([atom.GetX(),atom.GetY(),atom.GetZ()]);frac=xyz@np.linalg.inv(H)
        xyz=((frac+np.array([.5,.25,.1]))%1)@H;atom.SetVector(*xyz)
    assert ch.ComputeCharges(wrapped);qw=np.array(ch.GetPartialCharges())
    record['wrapped_origin_shift_test']=dict(fractional_translation=[.5,.25,.1],all_fractional_coordinates_wrapped=True,
        max_charge_difference_e=float(abs(q-qw).max()),charges_e=qw.tolist())
    record['reason']='Installed periodic EQeq is not invariant to an equivalent periodic representation of M002: 0.0601507574 e for an atom image and 1.2980250083 e for a wrapped whole-crystal origin shift. No algorithm patch or replacement scheme is authorized; all18 charged-state evaluations BLOCKED.'
    dump(BASE/'charge_M002_gate.json',record)
    p=BASE/'protocol.json';x=json.loads(p.read_text());x['arms']['charge'].update(status='BLOCKED',reason=record['reason']);dump(p,x)
    print(json.dumps({k:v for k,v in record.items() if not k.endswith('charges_e')},indent=2))
if __name__=='__main__':main()
