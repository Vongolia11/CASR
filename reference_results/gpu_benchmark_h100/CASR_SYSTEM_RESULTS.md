# LLaDA TriviaQA / HotpotQA system benchmark

Real generation-time measurements on one GPU, batch size 1, entropy trace enabled. 
**CASR-OOF-route-replay** executes 64-step generation and conditionally 128-step generation using previously saved grouped OOF decisions. The detector/controller inference is NOT measured, so this is not a fully deployed CASR end-to-end benchmark.

| Dataset | Method | n | Mean latency (s) | P95 (s) | Throughput (q/s) | Mean NFE | Peak alloc. (GiB) | Peak reserved (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| triviaqa | Direct-64 | 24 | 1.148 | 1.15123 | 0.87108 | 64.0 | 15.09185 | 15.31836 |
| triviaqa | Direct-128 | 24 | 2.29629 | 2.30251 | 0.43549 | 128.0 | 15.09185 | 15.31836 |
| triviaqa | CASR-OOF-route-replay | 24 | 1.9249 | 3.45433 | 0.51951 | 106.66667 | 15.09185 | 15.31836 |
| hotpotqa | Direct-64 | 24 | 1.15507 | 1.1571 | 0.86575 | 64.0 | 15.08803 | 15.23633 |
| hotpotqa | Direct-128 | 24 | 2.3089 | 2.31719 | 0.43311 | 128.0 | 15.08803 | 15.23633 |
| hotpotqa | CASR-OOF-route-replay | 24 | 1.73424 | 3.47016 | 0.57662 | 96.0 | 15.08803 | 15.23633 |

Do NOT compare historical hallucination rates to these timing values as if they were measured on the same generation outputs; quality numbers from the original exp2 labeled cohort are separate. Generated-position/s is not standard autoregressive tokens/s.

Direct-128 = 128 NFE; Direct-64 = 64; OOF route replay = 64 + 128 × trigger fraction.
