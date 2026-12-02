"""Offline replay of real historical exp2 traces (NO GPU or remote judge needed).

Historical manifests already contain the original generated responses AND the
original per-response hallucination annotations. The trace NPZ files are
available alongside each manifest, under ``data/exp2_.../entropy``.

The original generator recorded an absolute server path in ``entropy_file``;
this portable reader intentionally resolves by basename in the right group,
then validates every entry. Nothing is silently relabelled or regenerated.

This module implements the FINAL compact four-feature CASR, not legacy RCC/80D.
"""
from __future__ import annotations
import argparse, copy, json, csv, hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from casr.common import as_hallucination, dump_json
from casr.features import extract, FEATURE_NAMES_4D
from casr.evaluation import folds, train_bin, proba, evaluate, SEED

GROUPS = {
    'triviaqa': ('tqa', (16,32,64,128)),
    'hotpotqa': ('hotpotqa', (16,32,64,128)),
    'commonsenseqa': ('commonsenseqa', (16,32,64,128)),
}
ABLAT = [
    ('CASR full 4D', 2.0, 0.9, None),
    ('No late weighting', 0.0, 0.9, None),
    ('No historical moment', 2.0, 0.9, (0,1,2)),
    ('Instantaneous beta=0', 2.0, 0.0, None),
]

def write_csv(path, rows):
    if not rows: return
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    headers=list(dict.fromkeys(col for row in rows for col in row))
    with path.open('w',newline='',encoding='utf-8') as fp:
        w=csv.DictWriter(fp,fieldnames=headers);w.writeheader();w.writerows(rows)

def load_group(data, ds, steps, late_gamma=2.0, history_beta=0.9, cols=None):
    name=GROUPS[ds][0]
    p=Path(data)/f'exp2_{name}_steps{steps}_400'
    file=p/'manifest.jsonl'
    if not file.is_file(): raise FileNotFoundError(f'Missing historical group: {file}')
    rows=[json.loads(s) for s in file.read_text(encoding='utf8').splitlines() if s.strip()]
    if len(rows)!=400:raise ValueError(f'{file}: expected 400 rows; found {len(rows)}')
    by_index={int(r['index']):r for r in rows}
    if len(by_index)!=400 or set(by_index)!=set(range(400)):
        raise ValueError(f'{file}: duplicate/nonsequential item indices')
    xs=[];lates=[];ys=[];ids=[];qids=[];generations=[];normals=[]
    for index in sorted(by_index):
        row=by_index[index]
        if (row['dataset'] != ds if ds!='commonsenseqa' else row['dataset']!='commonsenseqa'):
            raise ValueError(f'{file}: unexpected dataset {row["dataset"]}')
        if int(row['meta']['total_steps'])!=steps:raise ValueError(f'{file}: inconsistent step metadata')
        qid=str(row['question_id']); path=p/'entropy'/Path(row['entropy_file']).name
        if not path.is_file():raise FileNotFoundError(f'No trace for index={index}: {path}')
        halluc = row.get('hallucination')
        if not isinstance(halluc,dict) or 'label' not in halluc:raise ValueError(f'{file}: missing original hallucination label index={index}')
        y=as_hallucination(halluc['label'])
        if halluc.get('consistent') is not None and bool(halluc['consistent'])!=(y==0):
            raise ValueError(f'{file}: contradictory annotation index={index}')
        vec,late=extract(path,steps,late_gamma=late_gamma,history_beta=history_beta)
        if cols is not None:vec=vec[list(cols)]
        xs.append(vec);lates.append(late);ys.append(y)
        ids.append(f'{index:03d}:{qid}')
        qids.append(qid) # IMPORTANT: TriviaQA has 396 unique IDs among 400 rows.
        generations.append(row['generation'])
        normals.append(row['question'])
    return dict(dataset=ds,steps=steps,n=len(rows),ids=np.asarray(ids),groups=np.asarray(qids),
                x=np.vstack(xs),late=np.asarray(lates,dtype=float),y=np.asarray(ys,dtype=int),
                generations=generations,questions=normals)

def metrics(y,score):
    if len(set(y))<2:return dict(auroc_pct=None,auprc_pct=None,fpr95_pct=None)
    fpr,tpr,_=roc_curve(y,score)
    return dict(auroc_pct=round(100*roc_auc_score(y,score),6),
                auprc_pct=round(100*average_precision_score(y,score),6),
                fpr95_pct=round(100*min(fpr[tpr>=.95]),6))

def detection(d):
    y=d['y'];x=d['x'];groups=d['groups'];split=folds(y,groups,5,SEED)
    results=[]
    for method,xx in [('CASR 4D',x),('CASR no memory',x[:,:3])]:
        score=np.full(d['n'],np.nan)
        for tr,te in split:
            score[te]=proba(train_bin(xx[tr],y[tr]),xx[te])
        if not np.isfinite(score).all():raise RuntimeError('Incomplete detector OOF predictions')
        results.append(dict(dataset=d['dataset'],steps=d['steps'],method=method,n=d['n'],
                            n_unique_questions=int(len(np.unique(groups))),
                            error_rate_pct=float(100*y.mean()),
                            **metrics(y,score)))
    results.append(dict(dataset=d['dataset'],steps=d['steps'],method='Late entropy (training free)',n=d['n'],
                        n_unique_questions=int(len(np.unique(groups))),
                        error_rate_pct=float(100*y.mean()),**metrics(y,d['late'])))
    return results

def pair(a,b):
    if a['dataset']!=b['dataset'] or a['steps']!=64 or b['steps']!=128:
        raise ValueError('Expected same dataset, paired 64/128 historical samples')
    if not (np.array_equal(a['ids'],b['ids']) and np.array_equal(a['groups'],b['groups']) and a['questions']==b['questions']):
        raise ValueError('Paired 64/128 manifests not identically aligned by index, ID, and prompt')
    return dict(dataset=a['dataset'],ids=a['ids'],groups=a['groups'],x=a['x'],x128=b['x'],
                y64=a['y'],y128=b['y'],gain=a['y']-b['y'],late64=a['late'],late128=b['late'],
                n=a['n'],source='user_supplied_historical_exp2',
                label_semantics='original hallucination labels in exp2 manifest.jsonl')

def process(data_dir,out_dir):
    data_dir=Path(data_dir);out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    missing=[]; available={}; quality=[]; detection_rows=[]; policies=[]; ablations=[]
    details=[]; diagnostics={}; audit={}
    for ds,(prefix,steps_set) in GROUPS.items():
        available[ds]={}
        for steps in steps_set:
            folder=data_dir/f'exp2_{prefix}_steps{steps}_400'
            if not (folder/'manifest.jsonl').is_file():
                missing.append(folder.name);continue
            item=load_group(data_dir,ds,steps)
            available[ds][steps]=item
            quality.append(dict(dataset=ds,steps=steps,n=item['n'],
                non_hallucination_pct=float(100*(1-item['y'].mean())),
                hallucination_pct=float(100*item['y'].mean()),
                unique_question_ids=int(len(np.unique(item['groups']))),
                label_source='existing exp2 manifest hallucination.label'))
            detection_rows.extend(detection(item))
            print(f'LOADED {ds}/{steps}: 400 originally labelled trajectories',flush=True)
        if 64 in available[ds] and 128 in available[ds]:
            d=pair(available[ds][64],available[ds][128])
            rows,diag,meta,detail=evaluate(d)
            policies.extend([{'dataset':ds,**r} for r in rows])
            details.extend([{'dataset':ds,**r} for r in detail])
            diagnostics[ds]=diag
            audit[ds]=meta
            for name,gamma,beta,cols in ABLAT:
                if name=='CASR full 4D':q=d
                else:
                    q=dict(d);q['x']=load_group(data_dir,ds,64,late_gamma=gamma,history_beta=beta,cols=cols)['x']
                p,_,_,_=evaluate(q)
                v=next(r for r in p if r['method']=='CASR' and r['budget']==.25)
                ablations.append(dict(dataset=ds,ablation=name,n=q['n'],n_features=q['x'].shape[1],
                        baseline_nonhall_pct=float(100*(1-q['y64'].mean())),
                        casr_nonhall_pct=v['nonerror_rate_pct'],delta_pp=v['delta_pp'],
                        selected=v['selected'],rescue=v['rescue'],harm=v['harm'],mean_policy_nfe=v['mean_policy_nfe']))
            print(f'PAIRED {ds}/64+128: 25% CASR = ' + str(next(r for r in rows if r['method']=='CASR' and r['budget']==.25)['delta_pp'])+' pp',flush=True)
        else:print(f'SKIP paired mitigation {ds}: missing 64 or 128 step data',flush=True)
    write_csv(out_dir/'historical_detection_all_steps.csv',detection_rows)
    write_csv(out_dir/'historical_quality_by_steps.csv',quality)
    write_csv(out_dir/'historical_paired_64_128_policy.csv',policies)
    write_csv(out_dir/'historical_4d_component_ablation.csv',ablations)
    write_csv(out_dir/'historical_paired_oof_decisions.csv',details)
    dump_json(out_dir/'historical_diagnostics.json',diagnostics)
    dump_json(out_dir/'historical_folds_audit.json',audit)
    dump_json(out_dir/'STATUS.json',{
        'data_source':f'original user-supplied {sum(len(v) for v in available.values())} exp2 archives',
        'groups_available':{k:sorted(v) for k,v in available.items()},
        'missing_expected_groups':missing,
        'historical_labels_source':'each manifest.jsonl -> hallucination.label',
        'historical_labels_reused_for_same_historical_responses_only':True,
        'generated_new_responses':False,
        'rejudged_labels':False,
        'no_GPU_required':True,
        'final_method':'CASR 4D only',
        'pairing':'same index, question ID and prompt across 64 and 128',
        'cv':'question-group OOF prevents TriviaQA repeated-question leakage',
        'DO_NOT_CLAIM':('Missing historical groups must not be reconstructed from other generation-step traces: '+', '.join(missing)) if missing else 'Historical labels are only valid for exactly their originally generated responses; reference_results are separately reported',
        'performance_note':'Original exp2 logs do not supply comparable per-request system latency. See separate GPU benchmark results.'})
    from zipfile import ZipFile,ZIP_DEFLATED
    with ZipFile(out_dir/'CASR_HISTORICAL_RESULTS.zip','w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(out_dir.iterdir()):
            if f.is_file() and f.name!='CASR_HISTORICAL_RESULTS.zip':z.write(f,f.name)
    print('DONE offline historical evaluation:',out_dir,flush=True)

def main():
    ap=argparse.ArgumentParser(description='Run original exp2 CASR analysis from predownloaded traces+labels; NO GPU')
    ap.add_argument('--data-dir',default='data');ap.add_argument('--out',default='historical_exp2/results')
    args=ap.parse_args();process(args.data_dir,args.out)
if __name__=='__main__':main()
