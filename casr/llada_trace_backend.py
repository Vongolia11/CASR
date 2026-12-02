"""Reference LLaDA-8B sampler with per-step entropy trace.

This is an independent reference adapter, not the original exp2 collector. The
four cached-series definitions are *approximately* matched; they require
protocol/feature parity checks against the original collector before a claim of
strict reproduction. Never silently reads exp3-gen or Dream sources.
"""
from __future__ import annotations
import random,time
import numpy as np

def torch_model(model_id,device='cuda'):
    import torch
    from transformers import AutoModel,AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(model_id,trust_remote_code=True)
    model=AutoModel.from_pretrained(model_id,trust_remote_code=True,torch_dtype=torch.bfloat16)
    model=model.to(device).eval()
    return model,tokenizer

def build_prompt(tokenizer,ds,question):
    if ds in ('csqa','arc_easy','sciq','arc_challenge'):instruction='Answer this multiple choice question. Return only the single correct option letter (A, B, C, D, or E).'
    else:instruction='Answer the question as briefly and factually as possible. Return only the short answer.'
    messages=[{'role':'user','content':instruction+'\n\n'+question}]
    try:
        rendered=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    except (AttributeError,ValueError,TypeError):
        rendered=instruction+'\n\n'+question+'\nAnswer:'
    ids=tokenizer(rendered,return_tensors='pt')['input_ids']
    return ids,rendered

def go(model,tokenizer,ds,question,steps,gen_length,block_length,seed,device='cuda',mask_id=126336):
    import torch
    if gen_length%block_length or steps%(gen_length//block_length):
        raise ValueError('steps must be divisible by number of blocks; gen_length divisible by block_length')
    blocks=gen_length//block_length;step_per_block=steps//blocks
    if step_per_block>block_length:
        raise ValueError('More steps per block than mask positions; unsupported reference collector schedule')
    random.seed(seed);np.random.seed(seed%(2**32-1));torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    ids,prompt=build_prompt(tokenizer,ds,question)
    ids=ids.to(device)
    plen=ids.shape[1]
    x=torch.cat((ids,torch.full((1,gen_length),mask_id,dtype=ids.dtype,device=device)),dim=1)
    log={'remaining_entropy_before_mean':[],'remaining_entropy_after_mean':[],
         'entropy_drop_proxy_mean':[],'revealed_token_entropy_mean':[],'revealed_counts':[]}
    nfe=0
    if device.startswith('cuda'):torch.cuda.synchronize()
    t0=time.perf_counter()
    with torch.inference_mode():
        for block in range(blocks):
            start=plen+block*block_length;end=start+block_length
            base=block_length//step_per_block
            remainder=block_length%step_per_block
            for st in range(step_per_block):
                active=torch.nonzero(x[0,start:end]==mask_id).flatten()+start
                k=base+(1 if st<remainder else 0)
                if len(active)<k:raise RuntimeError('Invalid mask transfer schedule')
                outputs=model(x)
                logits=outputs.logits[0,active].float()
                nfe+=1
                probabilities=torch.softmax(logits,dim=-1)
                confidence,choice=probabilities.max(dim=-1)
                entropy=-(probabilities*probabilities.clamp_min(1e-12).log()).sum(dim=-1)
                selected=torch.topk(confidence,k=k).indices
                # Same forward-pass entropy before/after transfer as a non-recomputed proxy.
                before=entropy.mean().item()
                kept=torch.ones(len(active),device=device,dtype=torch.bool);kept[selected]=False
                after=entropy[kept].mean().item() if kept.any() else float('nan')
                revealed=entropy[selected].mean().item() if k else float('nan')
                x[0,active[selected]]=choice[selected]
                log['remaining_entropy_before_mean'].append(before)
                log['remaining_entropy_after_mean'].append(after)
                log['entropy_drop_proxy_mean'].append(before-after if np.isfinite(after) else float('nan'))
                log['revealed_token_entropy_mean'].append(revealed)
                log['revealed_counts'].append(int(k))
    if device.startswith('cuda'):torch.cuda.synchronize()
    seconds=time.perf_counter()-t0
    generation=tokenizer.decode(x[0,plen:].tolist(),skip_special_tokens=True).strip()
    arrays={name:np.asarray(v,dtype=np.int32 if name=='revealed_counts' else np.float32)
            for name,v in log.items()}
    arrays.update(total_steps=np.asarray([steps],dtype=np.int32),
                  prompt_len=np.asarray([plen],dtype=np.int32),
                  gen_length=np.asarray([gen_length],dtype=np.int32))
    return {'generation':generation,'prompt':prompt,'seconds':seconds,'nfe':nfe,'npz_arrays':arrays}
