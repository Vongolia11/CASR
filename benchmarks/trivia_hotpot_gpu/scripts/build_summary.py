#!/usr/bin/env python3
"""Combine real GPU timing into a markdown handoff and one tiny upload zip."""
import argparse,csv,json,zipfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
rows=[];files=[]
for ds in ('triviaqa','hotpotqa'):
    d=a.root/ds;g=d/'gpu_summary.csv'
    if not g.is_file():print('Not yet complete:',ds);continue
    rows.extend(list(csv.DictReader(g.open(encoding='utf8'))))
    for f in ['gpu_summary.csv','gpu_samples.csv','run_protocol.json']:
        if (d/f).exists():files.append((d/f,ds+'/'+f))
if not rows:raise SystemExit('No GPU summary yet; run benchmark_qa.py first')
with (out/'CASR_SYSTEM_RESULTS.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
md=['# LLaDA TriviaQA / HotpotQA system benchmark','',
    'Real generation-time measurements on one GPU, batch size 1, entropy trace enabled. ',
    '**CASR-OOF-route-replay** executes 64-step generation and conditionally 128-step generation using previously saved grouped OOF decisions. '
    'The detector/controller inference is NOT measured, so this is not a fully deployed CASR end-to-end benchmark.','',
    '| Dataset | Method | n | Mean latency (s) | P95 (s) | Throughput (q/s) | Mean NFE | Peak alloc. (GiB) | Peak reserved (GiB) |',
    '|---|---|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
 md.append('| '+ ' | '.join([r['dataset'],r['method'],r['n'],r['mean_seconds'],r['p95_seconds'],r['serial_questions_per_second'],r['mean_nfe'],r['peak_cuda_allocated_gib'],r['peak_cuda_reserved_gib']])+' |')
md.extend(['','Do NOT compare historical hallucination rates to these timing values as if they were measured on the same generation outputs; '
 'quality numbers from the original exp2 labeled cohort are separate. Generated-position/s is not standard autoregressive tokens/s.','',
 'Direct-128 = 128 NFE; Direct-64 = 64; OOF route replay = 64 + 128 × trigger fraction.'])
(out/'CASR_SYSTEM_RESULTS.md').write_text('\n'.join(md)+'\n',encoding='utf8')
zip_path=out.parent/'CASR_TRIVIA_HOTPOT_GPU_BENCH_RESULTS.zip'
with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for src,arc in files:z.write(src,arc)
 for name in ['CASR_SYSTEM_RESULTS.csv','CASR_SYSTEM_RESULTS.md']:
  z.write(out/name,name)
print('UPLOAD:',zip_path)
