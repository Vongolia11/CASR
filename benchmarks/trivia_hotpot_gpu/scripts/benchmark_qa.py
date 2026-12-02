#!/usr/bin/env python3
"""Real single-GPU LLaDA QA runtime benchmark with frozen OOF route replay.

Measures real execution of Direct-64, Direct-128, and 64+selected128.
OOF decisions are PRECOMPUTED; this is not an end-to-end online controller.
"""
from __future__ import annotations
import argparse,csv,importlib,json,math,statistics,sys,time,hashlib
from pathlib import Path
import numpy as np

def qtl(v,p):
    v=sorted(v);x=p*(len(v)-1);lo=int(x);hi=min(lo+1,len(v)-1)
    return v[lo]*(hi-x)+v[hi]*(x-lo)

def read_jsonl(path):
    with path.open(encoding='utf-8') as f:
        for ln in f:
            if ln.strip(): yield json.loads(ln)

def _safe_float(x):
    return round(float(x),5) if np.isfinite(x) else None

def feature_from_live_trace(arrays,steps,feature_mod):
    """Replicate CASR four-feature cleaning in memory; overhead is timed separately."""
    clean={}
    for key in feature_mod.CHANNELS:
        vals=np.asarray(arrays[key],dtype=float).reshape(-1).copy()
        if len(vals)!=steps:raise ValueError(f'{key}: expected {steps} entries, got {len(vals)}')
        good=np.isfinite(vals)
        if good.sum()<max(4,int(.5*steps)):raise ValueError(f'{key}: insufficient finite values')
        if not good.all():
            ix=np.arange(steps);vals[~good]=np.interp(ix[~good],ix[good],vals[good])
        clean[key]=vals
    features=feature_mod._compact(clean,steps,2.0,0.9)
    if features.shape!=(4,) or not np.isfinite(features).all():raise ValueError('Invalid four features')
    return features

def timed_call(torch,go,model,tokenizer,row,steps,args,feature_mod,calculate_features):
    device=torch.device(args.device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start=time.perf_counter()
    result=go(model,tokenizer,row['dataset'],row['question'],steps,args.gen_length,args.block_length,
              int(args.seed)+int(row['id']),args.device)
    torch.cuda.synchronize(device)
    backend_wall=time.perf_counter()-start
    feature_sec=0.0
    if calculate_features:
        fs=time.perf_counter();vec=feature_from_live_trace(result['npz_arrays'],steps,feature_mod)
        feature_sec=time.perf_counter()-fs
        assert vec.shape==(4,)
    peak_alloc=torch.cuda.max_memory_allocated(device)/2**30
    peak_reserved=torch.cuda.max_memory_reserved(device)/2**30
    return {'seconds_outer_wall':backend_wall+feature_sec,'seconds_backend_go':float(result['seconds']),
            'feature_extraction_seconds':feature_sec,'nfe':int(result['nfe']),
            'prompt_tokens':int(result['npz_arrays']['prompt_len'][0]),
            'peak_allocated_gib':peak_alloc,'peak_reserved_gib':peak_reserved}

def summarize(rows,ds,method,gpu_name,load_s,controller_kind):
    vals=[float(r['seconds']) for r in rows]
    nfe=[int(r['nfe']) for r in rows]
    return {'dataset':ds,'method':method,'n':len(vals),'mean_seconds':_safe_float(statistics.mean(vals)),
            'median_seconds':_safe_float(statistics.median(vals)),'p95_seconds':_safe_float(qtl(vals,.95)),
            'total_seconds':_safe_float(sum(vals)), 'serial_questions_per_second':_safe_float(len(vals)/sum(vals)),
            'mean_nfe':_safe_float(statistics.mean(nfe)), 'nfe_per_second':_safe_float(sum(nfe)/sum(vals)),
            'peak_cuda_allocated_gib':_safe_float(max(r['peak_allocated_gib'] for r in rows)),
            'peak_cuda_reserved_gib':_safe_float(max(r['peak_reserved_gib'] for r in rows)),
            'gpu_name':gpu_name,'model_load_seconds':_safe_float(load_s),'batch_size':1,
            'routing_source':controller_kind,'latency_type':'measured reference sampler with trace computation, no queueing'}

def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True,help='root of this GitHub repository, containing casr/llada_trace_backend.py')
    p.add_argument('--questions-dir',type=Path,required=True)
    p.add_argument('--dataset',choices=('triviaqa','hotpotqa'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model-id',default='GSAI-ML/LLaDA-8B-Instruct')
    p.add_argument('--device',default='cuda:0');p.add_argument('--gen-length',type=int,default=128)
    p.add_argument('--block-length',type=int,default=32);p.add_argument('--seed',type=int,default=20261127)
    p.add_argument('--no-route-replay',action='store_true')
    p.add_argument('--force',action='store_true')
    a=p.parse_args()
    if a.gen_length%a.block_length or a.gen_length<=0: p.error('gen-length must be divisible by block-length')
    proj=a.project.resolve()
    if not (proj/'casr'/'llada_trace_backend.py').is_file():
        p.error(f'Backend not found at {proj}/casr/llada_trace_backend.py; use the GitHub repository root')
    fp=a.questions_dir/f'{a.dataset}_questions.jsonl';meta_file=a.questions_dir/f'{a.dataset}_cohort_meta.json'
    if not fp.is_file() or not meta_file.is_file():p.error(f'First run prepare_questions.py; missing {fp} or {meta_file}')
    saved=json.loads(meta_file.read_text(encoding='utf8'))
    if hashlib.sha256(fp.read_bytes()).hexdigest()!=saved['cohort_sha256']:p.error('Cohort changed since freezing')
    src=list(read_jsonl(fp));warm=[r for r in src if r['is_warmup']];records=[r for r in src if not r['is_warmup']]
    if len(records)!=saved['n'] or len(warm)!=saved['warmup']:p.error('Cohort count mismatch')
    if sum(bool(r['casr_25_oof_trigger']) for r in records)!=saved['n_selected']:p.error('Trigger count mismatch')
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'gpu_summary.csv').exists() and not a.force:
        print(f'Already completed {a.dataset}: {a.out}/gpu_summary.csv (use --force only if required)',flush=True);return
    sys.path.insert(0,str(proj))
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA is not available. Run on an H100 GPU node.')
    from casr.llada_trace_backend import torch_model,go
    from casr import features as feature_mod
    torch.cuda.set_device(torch.device(a.device))
    gpu_name=torch.cuda.get_device_name(torch.device(a.device))
    print(f'{a.dataset}: loading {a.model_id} on {gpu_name} once...',flush=True)
    t=time.perf_counter();model,tokenizer=torch_model(a.model_id,a.device)
    torch.cuda.synchronize(torch.device(a.device));load_s=time.perf_counter()-t
    for w in warm:
        for steps in (64,128):
            timed_call(torch,go,model,tokenizer,w,steps,a,feature_mod,False)
    raw=[];summ=[]
    for mode in ('Direct-64','Direct-128','CASR-OOF-route-replay'):
        if mode=='CASR-OOF-route-replay' and a.no_route_replay:continue
        for i,r in enumerate(records):
            t=time.perf_counter();calls=[]
            if mode=='Direct-64':cs=(64,)
            elif mode=='Direct-128':cs=(128,)
            else:cs=(64,128) if r['casr_25_oof_trigger'] else (64,)
            peaks=[]
            for st in cs:
                d=timed_call(torch,go,model,tokenizer,r,st,a,feature_mod,mode=='CASR-OOF-route-replay' and st==64)
                peaks.append(d)
            torch.cuda.synchronize(torch.device(a.device))
            measured_end_to_end=time.perf_counter()-t
            row={'dataset':a.dataset,'method':mode,'id':r['id'],
                 'question_sha256':r['question_sha256'],
                 'casr_25_oof_trigger':int(r['casr_25_oof_trigger']),
                 'nfe':sum(x['nfe'] for x in peaks),
                 'seconds':round(measured_end_to_end,7),
                 'backend_go_seconds':round(sum(x['seconds_backend_go'] for x in peaks),7),
                 'feature_extraction_seconds':round(sum(x['feature_extraction_seconds'] for x in peaks),7),
                 'peak_allocated_gib':max(x['peak_allocated_gib'] for x in peaks),
                 'peak_reserved_gib':max(x['peak_reserved_gib'] for x in peaks),
                 'prompt_tokens':peaks[0]['prompt_tokens'],
                 'n_forward_calls':len(peaks)}
            raw.append(row)
            if (i+1)%5==0 or i+1==len(records):print(f'  {mode}: {i+1}/{len(records)}',flush=True)
        these=[r for r in raw if r['method']==mode]
        provenance=('frozen grouped OOF decisions replayed; model-based decision lookup not timed'
                    if mode=='CASR-OOF-route-replay' else 'no routing')
        summary=summarize(these,a.dataset,mode,gpu_name,load_s,provenance)
        if mode=='CASR-OOF-route-replay':summary['trigger_rate_observed']=saved['trigger_rate_sample']
        else:summary['trigger_rate_observed']=0
        summ.append(summary)
        # Save partial results per mode to survive GPU scheduler interruption.
        write_csv(a.out/'gpu_samples_partial.csv',raw)
        write_csv(a.out/'gpu_summary_partial.csv',summ)
        print(json.dumps(summary,ensure_ascii=False),flush=True)
    write_csv(a.out/'gpu_samples.csv',raw);write_csv(a.out/'gpu_summary.csv',summ)
    settings={'dataset':a.dataset,'model_id':a.model_id,'backend_file':str(proj/'casr'/'llada_trace_backend.py'),
        'gen_length':a.gen_length,'block_length':a.block_length,'steps':[64,128],
        'n':len(records),'warmup':len(warm),'gpu':gpu_name,'model_load_seconds':load_s,
        'source_manifest':saved['manifest'],'source_oof_decisions':saved['OOF_source'],
        'trigger_fraction_in_sample':saved['trigger_rate_sample'],
        'batch_size':1,'includes_step_entropy_collection':True,
        'limit':'OOF route replay is a real measured execution of conditional calls, but not full online CASR policy inference. '
                'Classifier training/inference and historical exp2 protocol parity are not established; no deployment speedup claim.'}
    (a.out/'run_protocol.json').write_text(json.dumps(settings,indent=2),encoding='utf8')
    print(f'RESULTS {a.out}/gpu_summary.csv',flush=True)
if __name__=='__main__':main()
