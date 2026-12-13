"""Route the previously validated RASPALIB evaluator to the preserved local inputs."""
from pathlib import Path
import csv,json,hashlib
ROOT=Path(__file__).resolve().parents[2];BASE=Path(__file__).resolve().parent
EXPECTED='be398e4c9d8423250d427f4c56b59895552dfa4c2fd1df7daa8de66835b3aa59'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Paths:
    def __init__(self):
        with (ROOT/'evidence/provenance/SOURCE_PATH_MAP.csv').open(encoding='utf-8-sig',newline='') as f:self.rows=list(csv.DictReader(f))
    def project(self,relative):
        tail='/mof_selectivity_mechanisms/'+relative.replace('\\','/').lower()
        matches=[r for r in self.rows if r['original_source'].replace('\\','/').lower().endswith(tail)]
        assert len(matches)==1,(relative,len(matches))
        return ROOT/matches[0]['workspace_path']
def load():
    p=BASE/'fixed_position_energy_frozen.py';assert sha(p)==EXPECTED
    s=p.read_text(encoding='utf8')
    changes=[
        ('ROOT = OUT.parents[2]','ROOT = WORKSPACE_ROOT'),
        ("self.ff_path = template / 'force_field.json'","self.ff_path = RESOLVER.project(f'distribution/ARCMOF_MECH_V1_PC2/templates/{mof}/{mode}/force_field.json')"),
        ("self.sim_path = template / 'simulation_base.json'","self.sim_path = RESOLVER.project(f'distribution/ARCMOF_MECH_V1_PC2/templates/{mof}/{mode}/simulation_base.json')"),
        ("self.gas_path = SHARED / (gas+'.json')","self.gas_path = RESOLVER.project(f'distribution/ARCMOF_MECH_V1_PC2/shared/{gas}.json')"),
        ("cifs = list(template.glob('*.cif')); assert len(cifs) == 1\n        self.cif_path = cifs[0]",
         "self.cif_path = RESOLVER.project(f'distribution/ARCMOF_MECH_V1_PC2/templates/{mof}/{mode}/' + json.loads(self.sim_path.read_text())['Systems'][0]['Name'] + '.cif')"),
        ("'Co':27,'Zn':30", "'Co':27,'Ni':28,'Zn':30")]
    for old,new in changes:
        assert s.count(old)==1,old;s=s.replace(old,new)
    ns={'__file__':str(p),'__name__':'_phase4_original_fixed_position','RESOLVER':Paths(),'WORKSPACE_ROOT':ROOT}
    exec(compile(s,str(p),'exec'),ns)
    ns['ROOT']=ROOT
    return ns
