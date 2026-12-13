"""M002-only deterministic native energy checks of the specified TraPPE pair."""
import json,time
import numpy as np
from models import BASE,ROOT,native,dump

def main():
    ns=native('guest');Factory=ns['FixedPositionEnergy'];z=np.load(BASE/'control/guest_fixed_poses.npz');rows=[]
    # Source-authenticated conversion: VDWParameters(epsilon_K,sigma) uses
    # Units::KelvinToEnergy=R/(E_SI*NA), while beta uses kB_SI/E_SI.
    # R and NA*kB differ in this frozen engine's constants. Do not retune a model.
    native_K_to_betaK=ns['R']/(ns['NA']*ns['KB_SI'])
    for gas in ['CO2','N2']:
        f=Factory('M002',gas,'full');l=Factory('M002',gas,'lj_only')
        assert np.max(abs(f.cell-z[gas+'_cell']))<3e-11
        assert np.max(abs(f.cell-l.cell))<1e-12 and f.temperature==l.temperature==298
        for i,(pos,axis) in enumerate(zip(z['positions'],z['axes'])):
            a=f.energy(pos,axis,verify=i<2);b=l.energy(pos,axis)
            ljK=b['vdw_internal']/ns['KB'];reference=float(z[gas+'_LJ_K'][i])*native_K_to_betaK
            tol=max(1e-7,1e-9*abs(ljK))
            assert abs(ljK-reference)<=tol,(gas,i,ljK,reference)
            assert abs(a['vdw_internal']-b['total_internal'])<=max(1e-8,1e-11*abs(b['total_internal']))
            rows.append(dict(gas=gas,pose=i,LJ_native_K=ljK,LJ_independent_sum_K=reference,
                difference_K=ljK-reference,tolerance_K=tol,full_reduced=-a['log_weight'],full_coulomb_reduced=a['electrostatic_internal']/(ns['KB']*298)))
        for v in f.cell:
            original=f.energy(z['positions'][0],z['axes'][0]);shift=f.energy(z['positions'][0]+v,z['axes'][0])
            assert abs(original['log_weight']-shift['log_weight'])<max(1e-7,1e-10*abs(original['log_weight']))
        dump(BASE/f'control/{gas}_native_model_provenance.json',f.provenance)
    dump(BASE/'control/guest_native_gate.json',dict(status='PASS',poses=rows,native_K_to_betaK_ratio=native_K_to_betaK,
        unit_provenance='RASPA3 v3.0.29 commit3fdb4a1c4ba468ebea66d1a8619404e05aa800bb: units.cpp KelvinToEnergy/KB; forcefield/vdwparameters.ixx constructor. No energy calibration from observed values.',
        checks='Original cells/temperature/Ewald factory; published guest site parameters and geometry; neutral/full LJ equality; independent12A shifted LJ sums; periodic energy translations; native positions/COM write-through.'))
    print('PASS: M002 alternative-guest native energy conventions')
if __name__=='__main__':main()
