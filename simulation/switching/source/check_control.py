"""M002 native fixed-position consistency and timing; never launches production."""
import time,json,sys
import numpy as np
from backend import BASE,ROOT,load,sha
def main():
    ns=load();Factory=ns['FixedPositionEnergy'];z=np.load(BASE/'control/M002_fixed_poses.npz');rows=[]
    for gas in ['CO2','N2']:
        full=Factory('M002',gas,'full');lj=Factory('M002',gas,'lj_only')
        assert np.max(abs(full.cell-z[gas+'_cell']))<2e-11
        assert np.max(abs(full.cell-lj.cell))<1e-12
        assert full.temperature==lj.temperature==298
        started=time.time()
        for i,(pos,axis) in enumerate(zip(z[gas+'_positions'],z[gas+'_directions'])):
            f=full.energy(pos,axis,verify=i<3);l=lj.energy(pos,axis)
            # Charged and neutral models have exactly the same LJ Hamiltonian.
            denom=max(1,abs(l['total_internal']))
            assert abs(f['vdw_internal']-l['total_internal'])<max(1e-8,1e-11*denom),(gas,i,f,l)
            if i<8:
                rows.append(dict(gas=gas,index=i,full_kJ=f['total_kJmol'],LJ_kJ=l['total_kJmol'],full_vdw_kJ=f['vdw_kJmol'],coul_kJ=f['electrostatic_kJmol'],
                    WCA_kcal=float(z[gas+'_wca_kcal'][i]),native_reduced_full=-f['log_weight']))
        print(gas,'seconds for128 pairs:',time.time()-started,flush=True)
        for vector in full.cell:
            f=full.energy(z[gas+'_positions'][0]+vector,z[gas+'_directions'][0]);r=full.energy(z[gas+'_positions'][0],z[gas+'_directions'][0])
            assert abs(f['log_weight']-r['log_weight'])<max(1e-7,1e-10*abs(r['log_weight']))
        print(gas,'provenance',json.dumps(full.provenance),flush=True)
    (BASE/'control/fixed_pose_results.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf8')
    print('PASS: fixed-position input/cell/VDW/periodic consistency; stochastic endpoint validation still required.',flush=True)
if __name__=='__main__':main()
