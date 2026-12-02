"""Reference LLaDA generation 64/128. Gold answer never enters the prompt."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from casr.common import signature,read_jsonl,dump_json,append_jsonl,parse_letter
from casr.llada_trace_backend import go,torch_model

def deterministic_seed(seed,uid,steps):
    return int(hashlib.sha256(f'{seed}|{uid}|{steps}'.encode()).hexdigest()[:8],16)

def run(cohort,out,datasets,model_id,gen_length,block_length,seed):
    import torch
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[r for r in read_jsonl(cohort) if r['dataset'] in datasets]
    if not rows:raise ValueError('No matching cohort rows')
    if len(set(r['id'] for r in rows))!=len(rows):raise ValueError('Duplicate IDs')
    if gen_length%block_length!=0 or any(t%(gen_length//block_length) for t in (64,128)):
        raise ValueError('Invalid gen_length/blocks combination')
    metadata=dict(cohort_signature=signature(rows),datasets=datasets,model_id=model_id,steps=[64,128],
                  gen_length=gen_length,block_length=block_length,seed=seed,
                  sampler='reference_low_confidence_temp0',note='Not guaranteed identical to historical exp2')
    protocol=out/'GENERATION_PROTOCOL.json'
    if protocol.exists() and json.loads(protocol.read_text())!=metadata:raise RuntimeError('Protocol mismatch in output path')
    dump_json(protocol,metadata)
    model,tokenizer=torch_model(model_id,'cuda')
    for ds in datasets:
        items=[r for r in rows if r['dataset']==ds]
        for steps in (64,128):
            f=out/'pairs'/ds/f'{steps}.jsonl'
            old=list(read_jsonl(f)) if f.exists() else []
            cache={r['id']:r for r in old}
            if len(cache)!=len(old):raise RuntimeError(f'Duplicate generated entry {f}')
            if not set(cache).issubset({r['id'] for r in items}):raise RuntimeError(f'Unexpected generated IDs {f}')
            for j,item in enumerate(items):
                uid=item['id']
                if uid in cache:
                    record=cache[uid]
                    if record['question_hash']!=item['question_hash'] or not (out/record['npz_rel']).is_file():
                        raise RuntimeError(f'Incomplete cached trace {uid}')
                    continue
                s=deterministic_seed(seed,uid,steps)
                torch.cuda.reset_peak_memory_stats()
                z=go(model,tokenizer,ds,item['question'],steps,gen_length,block_length,s)
                peak_alloc=torch.cuda.max_memory_allocated() / 2**30
                peak_reserved=torch.cuda.max_memory_reserved() / 2**30
                trace_rel='traces/'+ds+'/'+str(steps)+'/'+hashlib.sha256(uid.encode()).hexdigest()[:22]+'.npz'
                dest=out/trace_rel;dest.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(dest,**z.pop('npz_arrays'))
                response=z['generation']
                parsed=parse_letter(response,item['choice_letters']) if item['label_mode']=='mcq_gold' else None
                record={'id':uid,'dataset':ds,'steps':steps,'question_hash':item['question_hash'],
                        'response':response,'parsed_answer':parsed,'seconds':float(z['seconds']),
                        'nfe':int(z['nfe']),'peak_allocated_gib':peak_alloc,'peak_reserved_gib':peak_reserved,
                        'seed':s,'npz_rel':trace_rel}
                append_jsonl(f,record)
                print(f'[{ds} {steps}] {j+1}/{len(items)} t={z["seconds"]:.3f}s',flush=True)
    print('COMPLETE generation',out,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--cohort',required=True);p.add_argument('--out',required=True)
    p.add_argument('--datasets',nargs='+',required=True);p.add_argument('--model-id',default='GSAI-ML/LLaDA-8B-Instruct')
    p.add_argument('--gen-length',type=int,default=128);p.add_argument('--block-length',type=int,default=32)
    p.add_argument('--seed',type=int,default=20261123);a=p.parse_args()
    run(a.cohort,a.out,a.datasets,a.model_id,a.gen_length,a.block_length,a.seed)
if __name__=='__main__':main()
