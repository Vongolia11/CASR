"""CPU end-to-end test with MOCK data only. Tests label pairing, four-feature
extraction, OOF evaluation, ablation, cost and no-NPZ packaging.
No synthetic numbers should ever enter the real report.
"""
import json,tempfile,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from casr.common import append_jsonl,signature,read_jsonl,dump_json
from casr.features import extract
from portable.cohort import convert,make
from portable.label import label,parse_verdict,alias_exact
from portable.load import load
from portable.analyze import analyze
from portable.package_results import package


def synthetic():
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);sample=[]
        # Diverse deterministic labels to ensure inner CV and outer OOF.
        for j in range(90):
            row={'id':f'{j}','question':f'Test question {j}: 2+2?',
                 'choices':{'label':['A','B','C','D'],'text':['3','4','5','6']},'answerKey':'B'}
            sample.append(convert('csqa',row))
        (root/'cohort.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sample))
        for steps in (64,128):
            for j,item in enumerate(sample):
                uid=item['id'];bad64=(j%3==0);bad128=(j%4==0)
                bad=bad64 if steps==64 else bad128
                response='A' if bad else 'B'
                rel=f'traces/csqa/{steps}/mock{j}.npz'
                path=root/rel;path.parent.mkdir(parents=True,exist_ok=True)
                rng=np.random.default_rng(j+steps)
                after=np.linspace(2.8,0.2,steps)+rng.normal(0,.12,steps)+(0.8 if bad else 0)
                before=after+.1
                drop=np.maximum(before-after,0)
                revealed=after+.2
                np.savez_compressed(path,total_steps=np.asarray([steps]),
                    remaining_entropy_before_mean=before,remaining_entropy_after_mean=after,
                    entropy_drop_proxy_mean=drop,revealed_token_entropy_mean=revealed)
                append_jsonl(root/'pairs/csqa'/f'{steps}.jsonl',
                    dict(id=uid,dataset='csqa',steps=steps,question_hash=item['question_hash'],
                    response=response,seconds=steps/64.,nfe=steps,peak_allocated_gib=15.,npz_rel=rel))
        assert extract(root/'traces/csqa/64/mock0.npz',64)[0].shape==(4,)
        label(root/'cohort.jsonl',root,['csqa'],'qwen','Qwen/Qwen3-8B')
        d=load(root,'csqa')
        assert d['n']==90 and d['x'].shape==(90,4)
        analyze(root,['csqa'])
        assert (root/'analysis'/'detection_64_128.csv').is_file()
        assert (root/'analysis'/'four_component_ablation.csv').is_file()
        assert (root/'analysis'/'policy_quality_compute.csv').is_file()
        assert len(list(read_jsonl(root/'labels/csqa/64.jsonl')))==90
        package(root,root/'results.zip')
        import zipfile
        with zipfile.ZipFile(root/'results.zip') as z:
            assert z.testzip() is None
            assert not any(n.endswith('.npz') for n in z.namelist())
        # Strict stale-label detection
        import shutil
        dup=root/'invalid';dup.mkdir()
        assert parse_verdict('{"correct":true} xxx')==1
        assert parse_verdict('{"correct":null}') is None
        assert alias_exact('Paris.',['Paris','Paris, France'])
        print('PASS: CPU synthetic cohort -> pair -> GOLD label -> 4D -> OOF -> ablation -> ZIP',flush=True)

if __name__=='__main__':synthetic()
