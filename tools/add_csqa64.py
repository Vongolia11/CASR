#!/usr/bin/env python3
"""Safely install the missing historical CSQA-64 archive into this portable release.

The historical annotations are tied to their exact responses; never transplant labels
between generations. Pairing is validated against the included 128-step cohort.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, sys, tempfile, zipfile
from pathlib import Path

NAME = 'exp2_commonsenseqa_steps64_400'

def read_manifest(path):
    rows=[json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
    if len(rows)!=400:raise ValueError(f'{path}: expected 400 rows, got {len(rows)}')
    byidx={int(r['index']):r for r in rows}
    if len(byidx)!=400 or set(byidx)!=set(range(400)):
        raise ValueError(f'{path}: IDs must be a permutation of 0..399')
    for idx, r in byidx.items():
        if r['dataset']!='commonsenseqa' or 'question' not in r or 'question_id' not in r:
            raise ValueError(f'Invalid question/dataset at index {idx}')
        if not isinstance(r.get('hallucination'),dict) or r['hallucination'].get('label') not in {'hallucination','non_hallucination'}:
            raise ValueError(f'Missing/incompatible historical label at index {idx}')
    return byidx

def main():
    p=argparse.ArgumentParser(description='Add historical CommonsenseQA 64-step data after verifying all 400 paired samples')
    p.add_argument('archive', type=Path, help='exp2_commonsenseqa_steps64_400.zip downloaded from UBELIX')
    p.add_argument('--repo', type=Path,default=Path(__file__).resolve().parents[1])
    a=p.parse_args();repo=a.repo.resolve();archive=a.archive.resolve()
    if not archive.is_file():raise FileNotFoundError(archive)
    existing=repo/'data'/NAME
    if existing.exists() and any(existing.iterdir()):raise FileExistsError(f'Existing data dir: {existing}. Back it up before importing.')
    p128=repo/'data'/'exp2_commonsenseqa_steps128_400'/'manifest.jsonl'
    old=read_manifest(p128)
    with tempfile.TemporaryDirectory(prefix='casr_csqa64_') as td:
        temp=Path(td)/NAME;temp.mkdir()
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:raise ValueError('Input ZIP CRC check failed')
            members={}
            for m in z.infolist():
                n=m.filename.removeprefix('./').strip('/')
                if not n or m.is_dir():continue
                if n in ('manifest.jsonl','run_config.json') or (n.startswith('entropy/') and n.endswith('.npz') and len(Path(n).parts)==2):
                    if n in members:raise ValueError(f'Duplicate ZIP entry: {n}')
                    members[n]=m
            traces=[n for n in members if n.startswith('entropy/') and n.endswith('.npz')]
            if 'manifest.jsonl' not in members or len(traces)!=400:raise ValueError('Expected manifest.jsonl and 400 entropy/*.npz files')
            for name,m in members.items():
                dest=temp/name;dest.parent.mkdir(parents=True,exist_ok=True)
                with z.open(m) as f, dest.open('wb') as out:shutil.copyfileobj(f,out,1024*1024)
        # Security: original metadata can contain real API credentials and server paths.
        # Sanitization does not change questions, generations, labels, or numerical traces.
        manifest=temp/'manifest.jsonl'
        cleaned=[]
        for line in manifest.read_text(encoding='utf8').splitlines():
            if not line.strip(): continue
            r=json.loads(line)
            r['entropy_file']='entropy/'+Path(r['entropy_file']).name
            cleaned.append(json.dumps(r,ensure_ascii=False))
        manifest.write_text('\n'.join(cleaned)+'\n',encoding='utf8')
        conf=temp/'run_config.json'
        if conf.exists():
            import re
            c=json.loads(conf.read_text(encoding='utf8'))
            if 'config_files' in c:
                c['config_files']={k:Path(v).name if isinstance(v,str) else v for k,v in c['config_files'].items()}
            def scrub(v):
                if isinstance(v,dict):
                    for k in list(v):
                        if k.lower() in ('api_key','secret','password','access_token','refresh_token','hf_token','authorization'):
                            v[k]='[REMOVED_FOR_PUBLIC_RELEASE]'
                        else:v[k]=scrub(v[k])
                elif isinstance(v,list):v=[scrub(x) for x in v]
                elif isinstance(v,str):
                    v=re.sub(r'/storage/homefs/[^\s\"\']+', '$PROJECT_ROOT', v)
                    v=re.sub(r'sk-[A-Za-z0-9]{16,}', '[REMOVED_FOR_PUBLIC_RELEASE]',v)
                return v
            conf.write_text(json.dumps(scrub(c),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        fresh=read_manifest(temp/'manifest.jsonl')
        for idx, r in fresh.items():
            ref=old[idx]
            if str(r['question_id'])!=str(ref['question_id']) or r['question']!=ref['question']:
                raise ValueError(f'CSQA64 and CSQA128 question mismatch at index {idx}')
            if int(r['meta']['total_steps'])!=64:raise ValueError(f'Incorrect step metadata at index {idx}')
            ent=temp/'entropy'/Path(r['entropy_file']).name
            if not ent.is_file():raise ValueError(f'Missing 64-step trace at index {idx}: {ent}')
        existing.parent.mkdir(parents=True,exist_ok=True)
        temp.rename(existing)
    filelist=repo/'data'/'ARCHIVE_AUDIT.json'
    audit=json.loads(filelist.read_text()) if filelist.exists() else []
    audit=[x for x in audit if x.get('group')!=NAME]
    h=hashlib.sha256()
    with archive.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    audit.append({'archive':archive.name,'group':NAME,'rows':400,'trace_files':400,'source_zip_size':archive.stat().st_size,'sha256':h.hexdigest(),'imported_after_initial_release':True})
    filelist.write_text(json.dumps(sorted(audit,key=lambda x:x['group']),indent=2,ensure_ascii=False)+'\n')
    print('SUCCESS: CommonsenseQA 64-step, 400 labelled responses + 400 NPZ traces installed.')
    print('Run: bash run_historical.sh')

if __name__=='__main__':main()
