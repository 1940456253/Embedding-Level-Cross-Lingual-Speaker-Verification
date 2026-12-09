from pathlib import Path
import argparse, json, shutil, hashlib
p=argparse.ArgumentParser(); p.add_argument('--root', required=True); args=p.parse_args()
base=Path(__file__).resolve().parent
for r in json.loads((base/'manifest.json').read_text(encoding='utf-8')):
    if not r.get('teacher_relative_path'): continue
    src=base/r['filename']; dst=Path(args.root)/r['teacher_relative_path']
    assert hashlib.sha256(src.read_bytes()).hexdigest()==r['sha256'], src
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest()!=r['sha256']: raise FileExistsError(dst)
    shutil.copyfile(src,dst)
    print(dst)
