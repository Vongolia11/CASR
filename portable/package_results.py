"""Export small tables/logs/metadata only; no NPZ or private HF cache."""
import argparse,zipfile
from pathlib import Path

def package(root,out):
    root=Path(root);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if not (root/'analysis'/'STATUS.json').is_file():raise FileNotFoundError('Analysis has not completed')
    names=[]
    for f in root.rglob('*'):
        if not f.is_file():continue
        relative=f.relative_to(root)
        if 'traces' in relative.parts:continue
        if f.suffix not in {'.jsonl','.json','.csv','.md'}:continue
        if f.stat().st_size > 20*1024*1024:continue
        names.append(f)
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(names):z.write(f,str(f.relative_to(root)))
    print('RESULTS ZIP (no NPZ):',out,'files',len(names),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();package(a.root,a.out)
if __name__=='__main__':main()
