"""Create only fixed-pose M002 validation inputs with the unchanged WCA kernel."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2];BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'work/phase1c_corrected_wca_20261114/scripts'))
from wca_model import Model,quat_directions,sha,R_ENGINE,T
def main():
    out=BASE/'control';out.mkdir(exist_ok=True)
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261114,2,58101])))
    frac=rng.random((10000,3));axes=quat_directions(rng.random((10000,3)))
    arrays={}
    for gas in ['CO2','N2']:
        m=Model('M002',gas);positions=frac[:128]@m.H;direction=axes[:128]
        energy=m.energies(positions,direction)
        saved=np.load(ROOT/f'work/phase1c_corrected_wca_20261114/jobs/M002/{gas}/s58101/weights.npy',mmap_mode='r')
        assert np.max(abs(np.exp(-energy/(R_ENGINE*T))-saved[:128]))<1e-14
        arrays[gas+'_positions']=positions;arrays[gas+'_directions']=direction;arrays[gas+'_wca_kcal']=energy;arrays[gas+'_cell']=m.H
    np.savez(out/'M002_fixed_poses.npz',**arrays)
    print('Prepared128 M002 positions/orientations for each gas; existing WCA weights match exactly.')
if __name__=='__main__':main()
