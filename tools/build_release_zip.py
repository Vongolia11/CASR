#!/usr/bin/env python3
"""Build a portable single ZIP with user-supplied original exp2 data, no checkpoints/caches."""
from __future__ import annotations
import argparse, hashlib, json, zipfile
from pathlib import Path

EXCLUDED={'__pycache__','.git','.venv','runs','outputs','.cache'}
SKIP_SUFFIX={'.pyc','.log','.tmp'}

def allowed(f,root):
    r=f.relative_to(root)
    return not any(x in EXCLUDED for x in r.parts) and f.suffix not in SKIP_SUFFIX

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description='Rebuild complete CASR release ZIP with all available original exp2 trace groups')
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--out',type=Path,default=None)
    args=ap.parse_args()
    root=args.repo.resolve()
    output=(args.out or (root.parent/(root.name+'.zip'))).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    files=[p for p in sorted(root.rglob('*')) if p.is_file() and allowed(p,root) and p.resolve()!=output]
    traces=sum(p.suffix=='.npz' and 'data' in p.relative_to(root).parts for p in files)
    data_groups=sum((p/'manifest.jsonl').is_file() for p in (root/'data').glob('exp2_*'))
    if not data_groups:raise RuntimeError('No historical data groups included')
    print(f'BUILD: {len(files)} files, {traces} historical traces, {data_groups}/12 groups; output={output}',flush=True)
    with zipfile.ZipFile(output,'w',allowZip64=True) as z:
        for n,p in enumerate(files,1):
            name=root.name+'/'+str(p.relative_to(root)).replace('\\','/')
            method=zipfile.ZIP_STORED if p.suffix in {'.npz','.pdf','.png','.jpg','.zip'} else zipfile.ZIP_DEFLATED
            z.write(p,name,compress_type=method,compresslevel=4 if method==zipfile.ZIP_DEFLATED else None)
            if n%1000==0:print(f'  Packed {n}/{len(files)}',flush=True)
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None,'Output ZIP CRC verification failed'
        assert len(z.namelist())==len(files),'Output ZIP file count mismatch'
    print(f'PASS ZIP {output} ({output.stat().st_size/1024**2:.1f} MiB)',flush=True)

if __name__=='__main__':main()
