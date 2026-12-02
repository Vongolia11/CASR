"""Grouped OOF CASR evaluation, detection, 4D ablations and quality/compute timings."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from casr.common import dump_json
from casr.evaluation import evaluate,folds,train_bin,proba,SEED
from portable.load import load

def csvout(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf8') as fh:
        fields=list(dict.fromkeys(key for row in rows for key in row))
        w=csv.DictWriter(fh,fieldnames=fields);w.writeheader();w.writerows(rows)

def detect(d):
    x64=d['x'];x128=d['x128'];splits=folds(d['y64'],d['groups'],5,SEED)
    result=[]
    for st,x in [(64,x64),(128,x128)]:
        y=d[f'y{st}']
        for name,xx in [('CASR 4D',x),('CASR no memory',x[:,:3])]:
            score=np.full(len(y),np.nan)
            for tr,te in splits:score[te]=proba(train_bin(xx[tr],y[tr]),xx[te])
            if not np.isfinite(score).all():raise RuntimeError('OOF prediction contains NaN')
            if len(set(y))>1:
                fpr,tpr,_=roc_curve(y,score)
                fpr95=float(100*min(fpr[tpr>=.95])) if np.any(tpr>=.95) else float('nan')
                auc=float(100*roc_auc_score(y,score));apr=float(100*average_precision_score(y,score))
            else:auc=apr=fpr95=float('nan')
            result.append(dict(dataset=d['dataset'],steps=st,method=name,n=d['n'],
                auroc_pct=auc,auprc_pct=apr,fpr95_pct=fpr95,
                positive_label_count=int(y.sum()),metric='pooled grouped OOF'))
    return result

def summarize_policy(d,rows,details):
    lookup={str(r['id']):r for r in details}
    bad=sum(str(x) not in lookup for x in d['ids'])
    if bad:raise ValueError('Missing OOF detail ID')
    times=d['time64'];t128=d['time128']
    out=[]
    for r in rows:
        method=r['method'];budget=r['budget']
        # Full-128 in the CASR evaluate() implementation is a 64 + 128
        # regenerate-all control, not direct-128. Always call it correctly.
        if method=='CASR':selected=np.asarray([bool(lookup[str(uid)]['CASR_25']) for uid in d['ids']]) if budget==.25 else None
        else:selected=None
        if selected is not None:
            observed=times+selected*t128
            r=dict(r)
            r['replayed_runtime_mean_s']=float(observed.mean())
            r['replayed_runtime_p95_s']=float(np.percentile(observed,95))
            r['replayed_throughput_qps']=float(len(observed)/observed.sum())
            r['selected_fraction']=float(selected.mean())
            r['gpu_peak_allocated_gib']=float(np.nanmax(np.maximum(d['mem64'],d['mem128'])))
        else:r=dict(r)
        r['dataset']=d['dataset'];r['label_semantics']=d['label_semantics'];out.append(r)
    return out

def analyze(root,datasets):
    root=Path(root);folder=root/'analysis';folder.mkdir(parents=True,exist_ok=True)
    detection=[];policies=[];abl=[];diag={};folds_info={};detail_all=[];systems=[];skipped={}
    specs=[('CASR full 4D',2.,.9,None),('No late weighting',0.,.9,None),
           ('No historical moment',2.,.9,(0,1,2)),('Instantaneous beta=0',2.,0.,None)]
    for ds in datasets:
        d=load(root,ds)
        systems.extend([dict(dataset=ds,strategy='Direct-64',n=d['n'],avg_latency_s=float(d['time64'].mean()),
                       p95_latency_s=float(np.percentile(d['time64'],95)),
                       throughput_qps=float(d['n']/d['time64'].sum()),nfe=64,
                       peak_allocated_gib=float(np.nanmax(d['mem64']))),
                        dict(dataset=ds,strategy='Direct-128',n=d['n'],avg_latency_s=float(d['time128'].mean()),
                       p95_latency_s=float(np.percentile(d['time128'],95)),
                       throughput_qps=float(d['n']/d['time128'].sum()),nfe=128,
                       peak_allocated_gib=float(np.nanmax(d['mem128'])))])
        try:
            detector=detect(d);perf,diagnostics,foldmeta,detail=evaluate(d)
            detection.extend(detector)
            policies.extend(summarize_policy(d,perf,detail))
            diag[ds]=diagnostics;folds_info[ds]=foldmeta
            detail_all.extend([{'dataset':ds,**x} for x in detail])
            for name,gamma,beta,columns in specs:
                q=load(root,ds,gamma,beta,columns)
                ap,_,_,_=evaluate(q)
                row=next(z for z in ap if z['method']=='CASR' and z['budget']==.25)
                abl.append(dict(dataset=ds,ablation=name,n=q['n'],n_features=q['x'].shape[1],
                    accuracy_baseline_64_pct=float(100*(1-q['y64'].mean())),
                    accuracy_casr_pct=row['nonerror_rate_pct'],delta_pp=row['delta_pp'],selected=row['selected'],
                    rescue=row['rescue'],harm=row['harm'],mean_policy_nfe=row['mean_policy_nfe']))
        except ValueError as ex:
            # Smoke cohorts are often single-class; don't invent AUROC.
            if d['n']<=32 and ('split' in str(ex).lower() or 'both classes' in str(ex).lower()):
                skipped[ds]=str(ex);print('SKIP tiny smoke cohort, no robust CV:',ds,ex,flush=True)
            else:raise
        print('ANALYZED',ds,flush=True)
    csvout(folder/'detection_64_128.csv',detection)
    csvout(folder/'policy_quality_compute.csv',policies)
    csvout(folder/'four_component_ablation.csv',abl)
    csvout(folder/'system_direct64_direct128.csv',systems)
    csvout(folder/'oof_policy_details.csv',detail_all)
    dump_json(folder/'diagnostics.json',diag);dump_json(folder/'fold_audit.json',folds_info)
    dump_json(folder/'STATUS.json',{'datasets':datasets,'smoke_cv_skipped':skipped,
        'note':'Fresh cohort results; NEVER substitute historical exp2 scores or old labels. Offline OOF, not deployed system.'})
    print('COMPLETE analysis:',folder,flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('--root',required=True);a.add_argument('--datasets',nargs='+',required=True)
    z=a.parse_args();analyze(z.root,z.datasets)
if __name__=='__main__':main()
