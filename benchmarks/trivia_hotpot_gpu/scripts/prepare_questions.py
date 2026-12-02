#!/usr/bin/env python3
"""Build a fixed, reproducible QA benchmark using original strict exp2 manifests.

No HF dataset download. No gold labels are read or sent into prompts.
"""
from __future__ import annotations
import argparse,hashlib,json,random,csv
from pathlib import Path

SOURCES={'triviaqa':'exp2_tqa_steps64_400','hotpotqa':'exp2_hotpotqa_steps64_400'}

def read_jsonl(path):
    with open(path,encoding='utf-8') as f:
        for lineno,line in enumerate(f,1):
            if line.strip():
                try: yield json.loads(line)
                except json.JSONDecodeError as ex:raise ValueError(f'{path}:{lineno}: {ex}')

def pick_question(row):
    for key in ('question','question_text','raw_question','original_question','query','input'):
        q=row.get(key)
        if isinstance(q,dict): q=q.get('question') or q.get('text') or q.get('input')
        if isinstance(q,str) and len(q.strip())>=5:
            return q.strip()
    return None

def load_decisions(path, dataset):
    """Use this repository's recomputed 400-item grouped-OOF historical decisions."""
    if not path.is_file():raise FileNotFoundError(f'Missing offline OOF result: {path}; first run bash run.sh')
    decision={}
    with path.open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['dataset']!=dataset:continue
            # Historical OOF IDs are <index>:<question_id>; int index pairs with manifest.
            idx=int(row['id'].split(':',1)[0]);v=row['CASR_25'].strip().lower()
            if v not in ('true','false'):raise ValueError(f'Invalid historical CASR_25: {v}')
            if idx in decision:raise ValueError(f'Duplicate OOF decision index {idx} in {dataset}')
            decision[idx]=(v=='true')
    return decision

def prepare(root,output,dataset,n,warmup,seed,manifest_override=None,decision_override=None):
    src=root/'data'/SOURCES[dataset]/'manifest.jsonl' if manifest_override is None else manifest_override
    decisions_path=(root/'reference_results'/'recomputed_exp2'/'historical_paired_oof_decisions.csv') if decision_override is None else decision_override
    if not src.is_file():raise FileNotFoundError(f'Missing exp2 manifest: {src}')
    decisions=load_decisions(decisions_path,dataset)
    by_index={}
    missing=[]
    for row in read_jsonl(src):
        if 'index' not in row:raise ValueError(f'No index in {src}; keys: {list(row)}')
        idx=int(row['index'])
        if idx in by_index:raise ValueError(f'Duplicate manifest index: {idx}')
        q=pick_question(row)
        if q is None:missing.append((idx,list(row.keys())))
        else:by_index[idx]=q
    usable=sorted(set(by_index).intersection(decisions))
    if len(usable)<n+warmup:
        suffix=(f'Example missing-question manifest keys: {missing[:2]}' if missing else '')
        raise RuntimeError(f'{dataset}: only {len(usable)} questions with explicit text and decisions; '
                           f'need {n+warmup}. {suffix}. No fake questions substituted.')
    rnd=random.Random(seed + (1 if dataset=='hotpotqa' else 0))
    rnd.shuffle(usable)
    sampled=usable[:n+warmup]
    benchmark=sampled[:n];warmup_ids=sampled[n:]
    rows=[]
    for idx in [*benchmark,*warmup_ids]:
        q=by_index[idx]
        rows.append({'dataset':dataset,'id':idx,'question':q,'question_sha256':hashlib.sha256(q.encode('utf-8')).hexdigest(),
                     'casr_25_oof_trigger':decisions[idx],'is_warmup':idx in warmup_ids,
                     'manifest_source':str(src.relative_to(root)) if src.is_relative_to(root) else str(src)})
    output.mkdir(parents=True,exist_ok=True)
    fp=output/f'{dataset}_questions.jsonl'
    payload=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
    if fp.exists() and fp.read_text(encoding='utf-8')!=payload:
        raise RuntimeError(f'Existing benchmark cohort differs: {fp}; choose new output directory')
    fp.write_text(payload,encoding='utf-8')
    summary={'dataset':dataset,'n':n,'warmup':warmup,'seed':seed,'manifest':str(src),'OOF_source':str(decisions_path),
             'n_selected':sum(decisions[i] for i in benchmark),'trigger_rate_sample':sum(decisions[i] for i in benchmark)/n,
             'n_candidates_total':len(usable),'cohort_sha256':hashlib.sha256(payload.encode('utf-8')).hexdigest(),
             'note':'OOF trigger decisions frozen before timing; no test label is used for routing or sampling'}
    (output/f'{dataset}_cohort_meta.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(f'Prepared {dataset}: n={n}, warmup={warmup}, selected={summary["n_selected"]}/{n}, path={fp}',flush=True)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=SOURCES,default=list(SOURCES))
    p.add_argument('--n',type=int,default=24);p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--seed',type=int,default=20261127)
    a=p.parse_args()
    if a.n<4 or a.warmup<1: p.error('n >=4 and warmup>=1 required')
    for ds in a.datasets:prepare(a.root.resolve(),a.out.resolve(),ds,a.n,a.warmup,a.seed)
if __name__=='__main__':main()
