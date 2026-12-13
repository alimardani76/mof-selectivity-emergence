"""Fetch only immutable, hash-checked inputs; no git or RASPA required for neutral arm."""
import argparse, hashlib, json, shutil, urllib.request, time
from pathlib import Path
BASE=Path(__file__).resolve().parent
SPEC=json.loads((BASE/'inputs.json').read_text())
DATA=BASE/'inputs'

def git_hash(b): return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def manifest():
    return SPEC['files']|{f'structures/original_CIFs/{v[0]}_repeat.cif':v[1] for v in SPEC['structures'].values()}
def fetch(local=None):
    for path,sha in manifest().items():
        dest=DATA/path
        if dest.exists() and git_hash(dest.read_bytes())==sha: continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        if local:
            b=(Path(local)/path).read_bytes()
            if git_hash(b)!=sha:
                # Git's autocrlf setting may have changed line endings on checkout.
                for candidate in [b.replace(b'\r\n',b'\n'),b.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')]:
                    if git_hash(candidate)==sha: b=candidate;break
        else:
            url=f"https://raw.githubusercontent.com/{SPEC['repository']}/{SPEC['commit']}/{path}"
            for k in range(3):
                try:
                    with urllib.request.urlopen(url,timeout=60) as f:b=f.read()
                    break
                except Exception:
                    if k==2:raise
                    time.sleep(2)
        if git_hash(b)!=sha:raise ValueError(f'Input checksum mismatch: {path}')
        tmp=dest.with_suffix(dest.suffix+'.tmp');tmp.write_bytes(b);tmp.replace(dest)
        print('Verified',path,flush=True)
    print('All pinned inputs verified.',flush=True)
def verify():
    for p,s in manifest().items():
        if not (DATA/p).is_file() or git_hash((DATA/p).read_bytes())!=s:raise RuntimeError('Run prepare.py: missing or modified '+p)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--repo',help='Optional local checkout of pinned commit, for offline operation');a=a.parse_args();fetch(a.repo)
