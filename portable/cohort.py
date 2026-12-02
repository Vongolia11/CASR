"""Create reproducible public validation cohorts with non-leaking prompts."""
import argparse,hashlib,json,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from casr.common import signature,dump_json,read_jsonl

SOURCES={
 'csqa':('tau/commonsense_qa',None,'validation'),
 'arc_easy':('allenai/ai2_arc','ARC-Easy','validation'),
 'sciq':('allenai/sciq',None,'validation'),
 'triviaqa':('mandarjoshi/trivia_qa','unfiltered.nocontext','validation'),
 'hotpotqa':('hotpotqa/hotpot_qa','distractor','validation'),
}

def choices_row(ds,question,raw_labels,values,answer,uid):
    raw_labels=[str(x).strip().upper() for x in raw_labels]
    values=[str(x).strip() for x in values]
    if len(raw_labels)!=len(values) or not 2<=len(values)<=5 or len(set(raw_labels))!=len(values):
        raise ValueError(f'Invalid choice layout {ds} {uid}')
    a=str(answer).strip().upper()
    if a in raw_labels: answer_idx=raw_labels.index(a)
    elif a in [str(j+1) for j in range(len(values))]: answer_idx=int(a)-1
    else:raise ValueError(f'Missing gold option {ds} {uid} key={answer!r}')
    letters=[chr(65+j) for j in range(len(values))]
    prompt='Question: '+str(question).strip()+'\n'+'\n'.join(f'{k}. {v}' for k,v in zip(letters,values))
    return dict(dataset=ds,id=f'{ds}:{uid}',question=prompt,question_original=str(question).strip(),
                question_hash=signature({'dataset':ds,'text':prompt}),
                answer=letters[answer_idx],gold_text=values[answer_idx],choice_letters=letters,
                gold_aliases=[values[answer_idx]],label_mode='mcq_gold')

def convert(ds,row):
    if ds in ('csqa','arc_easy'):
        ch=row['choices'];return choices_row(ds,row['question'],ch['label'],ch['text'],row['answerKey'],row['id'])
    if ds=='sciq':
        question=str(row['question']).strip()
        items=[str(row[k]).strip() for k in ('correct_answer','distractor1','distractor2','distractor3')]
        h=signature({'dataset':ds,'q':question})
        order=list(range(4));random.Random(int(h[:12],16)).shuffle(order)
        return choices_row(ds,question,['A','B','C','D'],[items[k] for k in order],
                           chr(65+order.index(0)),h[:18])
    if ds=='triviaqa':
        ans=row.get('answer') or {}
        if not isinstance(ans,dict):raise ValueError('TriviaQA answer must have aliases and value')
        aliases=list(ans.get('aliases') or [])
        gold=str(ans.get('value') or '').strip()
        if not gold:raise ValueError('Empty TriviaQA gold')
        aliases=[gold]+[str(v).strip() for v in aliases if str(v).strip()]
        raw_question=str(row['question']).strip()
        uid=str(row.get('question_id') or signature({'question':raw_question})[:18])
        return dict(dataset=ds,id=f'{ds}:{uid}',question=raw_question,question_original=raw_question,
                    question_hash=signature({'dataset':ds,'text':raw_question}),answer=gold,
                    gold_aliases=list(dict.fromkeys(aliases)),label_mode='reference_judge')
    if ds=='hotpotqa':
        raw_question=str(row['question']).strip();gold=str(row['answer']).strip()
        if not gold:raise ValueError('Empty HotpotQA gold')
        uid=str(row.get('id') or row.get('_id') or signature({'q':raw_question})[:18])
        return dict(dataset=ds,id=f'{ds}:{uid}',question=raw_question,question_original=raw_question,
                    question_hash=signature({'dataset':ds,'text':raw_question}),answer=gold,
                    gold_aliases=[gold],label_mode='reference_judge')
    raise ValueError(ds)

def make(datasets,limit,out,seed=20261123,buffer_size=2048,streams=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    target=out/'cohort.jsonl';meta_path=out/'COHORT_PROTOCOL.json'
    if target.exists() or meta_path.exists():
        if not (target.exists() and meta_path.exists()):raise RuntimeError('Partial existing cohort; use a fresh --out')
        existing=json.loads(meta_path.read_text())
        if existing['datasets']!=datasets or existing['limit']!=limit or existing['seed']!=seed:
            raise RuntimeError('Cached cohort configuration mismatch. Choose a NEW run directory.')
        rows=list(read_jsonl(target))
        if len(rows)!=limit*len(datasets) or signature(rows)!=existing['cohort_hash']:
            raise RuntimeError('Cached cohort corrupted')
        print('REUSE cohort:',target,flush=True);return rows
    allrows=[]
    for ds in datasets:
        repo,cfg,split=SOURCES[ds]
        if streams is not None:
            stream=iter(streams[ds])
        else:
            from datasets import load_dataset
            kwargs=dict(split=split,streaming=True)
            stream=load_dataset(repo,cfg,**kwargs) if cfg is not None else load_dataset(repo,**kwargs)
            stream=iter(stream.shuffle(seed=seed,buffer_size=buffer_size))
        seen=set();subset=[]
        for raw in stream:
            z=convert(ds,raw)
            if z['id'] in seen:continue
            seen.add(z['id']);subset.append(z)
            if len(subset)==limit:break
        if len(subset)!=limit:raise RuntimeError(f'{ds}: only {len(subset)} valid unique rows; asked {limit}')
        allrows.extend(subset);print(f'COHORT {ds}: {len(subset)}',flush=True)
    target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in allrows),encoding='utf8')
    info={'datasets':datasets,'limit':limit,'seed':seed,'buffer_size':buffer_size,'cohort_hash':signature(allrows),
          'source_repos':{ds:{'repo':SOURCES[ds][0],'config':SOURCES[ds][1],'split':SOURCES[ds][2]} for ds in datasets},
          'label_protocol':'Gold withheld from prompts. Original exp2 labels are never reused.'}
    dump_json(meta_path,info);return allrows

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--datasets',nargs='+',choices=SOURCES,required=True)
    p.add_argument('--limit',type=int,default=200);p.add_argument('--seed',type=int,default=20261123)
    a=p.parse_args();assert a.limit>0
    make(a.datasets,a.limit,a.out,a.seed)
if __name__=='__main__':main()
