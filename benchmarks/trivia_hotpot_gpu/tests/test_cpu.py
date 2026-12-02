import importlib.util,json,sys,tempfile
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parents[1]
PROJECT=Path('/mnt/data/_casr_bench_work/CASR_Final_Required_Experiments')

def mod(path,name):
 spec=importlib.util.spec_from_file_location(name,path)
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
pr=mod(HERE/'scripts/prepare_questions.py','prep')
bm=mod(HERE/'scripts/benchmark_qa.py','bench')
sm=mod(HERE/'scripts/build_summary.py','summary') if False else None
# exact 4D feature compatibility on realistic synthetic entropy arrays
sys.path.insert(0,str(PROJECT))
from casr.features import extract,CHANNELS
with tempfile.TemporaryDirectory() as td:
 root=Path(td);ds='triviaqa';manifest=root/'outputs'/'exp2_tqa_steps64_400'/'manifest.jsonl'
 oof=root/'outputs'/'casr_final_missing_n200'/'mitigation_64'/'triviaqa_oof_details.jsonl'
 manifest.parent.mkdir(parents=True);oof.parent.mkdir(parents=True)
 manifest.write_text(''.join(json.dumps({'index':i,'question':f'Question number {i}: who wrote Example?'})+'\n' for i in range(50)))
 oof.write_text(''.join(json.dumps({'id':str(i),'CASR_25':i%4==0})+'\n' for i in range(50)))
 c=pr.prepare(root,root/'sample',ds,16,2,20261127)
 assert c['n']==16
 c2=pr.prepare(root,root/'sample',ds,16,2,20261127)
 assert c2==c
 rows=list(pr.read_jsonl(root/'sample'/'triviaqa_questions.jsonl'))
 assert len(rows)==18 and len(set(r['id'] for r in rows))==18
 assert sum(r['casr_25_oof_trigger'] for r in rows if not r['is_warmup'])==c['n_selected']
 steps=64
 grid=np.arange(steps,dtype=np.float32)
 arrays={k:np.sin(grid/12)*.1+0.4 for k in CHANNELS}
 arrays['remaining_entropy_after_mean'][-1]=np.nan
 arrays['total_steps']=np.array([steps],dtype=np.int32)
 npz=root/'test.npz';np.savez(npz,**arrays)
 a,_=extract(npz,steps)
 b=bm.feature_from_live_trace(arrays,steps,importlib.import_module('casr.features'))
 np.testing.assert_allclose(a,b,atol=1e-8)
 s=bm.summarize([{'seconds':1.,'nfe':64,'peak_allocated_gib':21,'peak_reserved_gib':23},
                  {'seconds':2.,'nfe':64,'peak_allocated_gib':22,'peak_reserved_gib':23}],
               'triviaqa','Direct-64','Mock',3.5,'none')
 assert s['serial_questions_per_second']==round(2/3,5)
 assert s['mean_nfe']==64
print('PASS: manifest -> frozen questions -> OOF selection -> identical 4D features -> runtime summary')
