# Final measured results and evaluation protocol

The final four-feature CASR measured results are fully documented in `results/ALL_RESULTS_MASTER_CN.md` with original CSVs in `results/new_experiments/`.

## Detection
All LLaDA datasets have 64- and 128-step pooled, grouped OOF scores for the final four-feature detector, including AUROC/AUPRC/FPR95. Five dataset cohorts are used: 400 each for original CSQA, TriviaQA, HotpotQA; 200 each for new ARC-Easy and SciQ. Historical three-dataset hallucination labels and new option-correctness labels have different annotation semantics. Model-quality, error detection and hallucination detection are not interchangeable names for all datasets.

## Mitigation
64-step starting answer -> independent 128-step candidate, with a max 25% budget for main results. Baseline quality and CASR quality on TriviaQA: 32.50 -> 35.25%; HotpotQA 25.25 -> 27.00%; CSQA 81.50 -> 81.50%; ARC-Easy 93.50 -> 93.50%; SciQ 93.00 -> 93.00%. The chosen output is evaluated from the paired cache, not an independently confirmed real-time deployment run. Full paired collection always paid for both branches. No-op results are real observations.

## 128-step baseline
Two different candidate operations are evaluated separately: independent cached 64-step fallback, or independent 128-step retry. Only the latter is available on ARC-Easy and SciQ. A fallback is not a 128->256 continuation. In 200/200 retry pairs in each new dataset, nominally fresh-seeded 128-step outputs were the same as the initial 128-step response under temperature=0.

## Ablations
The now completed feature ablation compares full four-feature CASR, no late weighting, no historical moment (3D), and beta=0. The raw CSV has outcomes for all five datasets and detection AUC. Late weighting is not uniformly beneficial across all datasets. Baseline changes are not hidden.

## Cost
The 64-start policy equivalent NFE is 64+128*rho, whereas pair collection requires both 64- and 128-step generations (192 NFE). ARC-Easy and SciQ have separately measured single-run latencies in new result files. A conditional serving speedup has not been empirically established.

## Literature refs and Dream
TraceDet and its published baseline rows are from a different evaluation split/protocol, recorded in `results/tables/tracedet_published_all_baselines_64_128.csv`; locally computed TRE is in `results/verified`. Dream has single-feature entropy AUROC, not the full four-feature model.
