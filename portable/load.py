"""Strict paired loader for self-generated cohorts with fresh labels."""
import numpy as np
from pathlib import Path
from casr.common import read_jsonl
from casr.features import extract

def load(out,ds,gamma=2.,beta=.9,feature_cols=None):
    out=Path(out)
    cohort={r['id']:r for r in read_jsonl(out/'cohort.jsonl') if r['dataset']==ds}
    if not cohort:raise ValueError('No cohort for '+ds)
    allsteps={}
    for steps in (64,128):
        responses=list(read_jsonl(out/'pairs'/ds/f'{steps}.jsonl'))
        labels=list(read_jsonl(out/'labels'/ds/f'{steps}.jsonl'))
        b={r['id']:r for r in responses};l={r['id']:r for r in labels}
        if len(b)!=len(responses) or len(l)!=len(labels) or set(b)!=set(cohort) or set(l)!=set(cohort):
            raise RuntimeError(f'{ds} {steps}: missing or duplicated response/label rows')
        records={}
        for uid in cohort:
            q=cohort[uid];p=b[uid];y=l[uid]
            if not(p['question_hash']==y['question_hash']==q['question_hash'] and p['response']==y['response']):
                raise RuntimeError(f'{ds}/{steps}/{uid}: cohort/response/label mismatch')
            if y['label'] not in (0,1) or y['correct'] not in (0,1) or y['label']!=1-y['correct']:
                raise RuntimeError(f'{ds}/{steps}/{uid}: unknown/invalid gold label; audit labels first')
            x,h=extract(out/p['npz_rel'],steps,mode='compact',late_gamma=gamma,history_beta=beta)
            if feature_cols is not None:x=x[list(feature_cols)]
            records[uid]=(x,h,int(y['label']),float(p['seconds']),float(p.get('peak_allocated_gib',float('nan'))))
        allsteps[steps]=records
    ids=sorted(cohort)
    return dict(dataset=ds,ids=np.asarray(ids),groups=np.asarray([cohort[i]['question_hash'] for i in ids]),
        x=np.vstack([allsteps[64][i][0] for i in ids]),x128=np.vstack([allsteps[128][i][0] for i in ids]),
        y64=np.asarray([allsteps[64][i][2] for i in ids],int),y128=np.asarray([allsteps[128][i][2] for i in ids],int),
        gain=np.asarray([allsteps[64][i][2]-allsteps[128][i][2] for i in ids],int),
        late64=np.asarray([allsteps[64][i][1] for i in ids]),late128=np.asarray([allsteps[128][i][1] for i in ids]),
        time64=np.asarray([allsteps[64][i][3] for i in ids]),time128=np.asarray([allsteps[128][i][3] for i in ids]),
        mem64=np.asarray([allsteps[64][i][4] for i in ids]),mem128=np.asarray([allsteps[128][i][4] for i in ids]),
        n=len(ids),source='fresh_reference_sampler',
        label_semantics=('1=incorrect MCQ gold accuracy' if ds in ('csqa','arc_easy','sciq')
                        else '1=incorrect against reference (Qwen semantic judge or exact gold alias)'))
