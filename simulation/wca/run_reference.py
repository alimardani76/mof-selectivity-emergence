"""Representative corrected WCA calculation with the original PCG64 draws."""
import argparse,json,gzip,hashlib
from pathlib import Path
import numpy as np
from wca_model import Model,quat_directions,R_ENGINE,T
p=argparse.ArgumentParser();p.add_argument('--alias',choices=['M029','M085'],default='M085');p.add_argument('--seed',type=int,default=58101);p.add_argument('--attempts',type=int,default=1000000);a=p.parse_args();assert a.attempts>0 and a.attempts<=1000000 and a.attempts%10000==0
ref={r['gas']:r for p0 in sorted((Path(__file__).parent/'results').glob('*.jsonl.gz')) for r in map(json.loads,gzip.decompress(p0.read_bytes()).splitlines()) if r['alias']==a.alias and r['seed_label']==a.seed}
for gas in ['CO2','N2']:
 r=ref[gas]; m=Model(a.alias,gas); rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(r['rng_entropy'])));w=[]; hash_matches=0
 for i in range(a.attempts//10000):
  fractional=rng.random((10000,3));u=rng.random((10000,3)); directions=quat_directions(u); hash_matches+=int(hashlib.sha256(fractional.tobytes()+directions.tobytes()).hexdigest()==r['configuration_draw_hashes'][i]);w.append(np.exp(-m.energies(fractional@m.H,directions)/(R_ENGINE*T)))
 B=float(np.concatenate(w).mean()); print(a.alias,gas,B, 'reference full-stream',r['B_cumulative'], 'byte-identical draw chunks',hash_matches,'/',a.attempts//10000);
 if a.attempts==1000000: assert abs(B-r['B_cumulative'])<1e-10
