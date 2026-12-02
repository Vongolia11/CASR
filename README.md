> **CODE-ONLY REPOSITORY PACKAGE:** the 4,800 historical `.npz` files and their original manifests are NOT included here. To run `bash run_historical.sh`, restore the `data/` directory from the **CASR_GitHub_Exp2_Historical_OneClick_12groups.zip** Release asset. The `run.sh smoke`/`run.sh full` fresh GPU pipeline does not need historical exp2 data.

# CASR: One-click code + historical exp2 labelled trajectories

> **This expanded release includes the original historical exp2 trajectories AND their response-matched hallucination labels for CPU reanalysis.** It also includes a separate one-click pipeline for fresh GPU generations, which must be labelled anew. Neither model checkpoints nor the entire `dllm-HD` tree is included. All 12/12 original exp2 groups are present and verified (4,800 labelled trajectories across three datasets and four step budgets).

**One final method only:** four-feature CASR: late residual entropy, late reveal uncertainty, late commitment gain, and late-weighted historical second-moment volatility. It is trained on *64-step traces only* to rank expected benefit of one independent 128-step regeneration. No legacy RCC, 80D, or hidden experiment variants.


## Historical labelled exp2 data: offline reproduction without any GPU

The included `data/exp2_*/manifest.jsonl` and `entropy/*.npz` are **original generated responses + their exact original hallucination annotations**, not merely downloaded benchmark questions. Available: full 16/32/64/128-step trajectories for TriviaQA, HotpotQA, and CommonsenseQA (400 responses per group, 4,800 trace files total). All original historical response-matched labels are included. Existing labels are valid *only* for these same historical responses.

```bash
python -m pip install numpy scipy scikit-learn
bash run_historical.sh
# Or simply: bash run.sh  # defaults to this historical CPU-only analysis
```

These commands reproduce the historical 16/32/64/128-step detection and paired 64/128 CASR-policy results for all three datasets without loading LLaDA or a judge. It checks IDs and prompts before comparing paired 64/128 answers. Original results are written to `historical_exp2/results/` (not to the files for fresh-generation experiments).

## Verified historical reproduction (12/12 groups, all 400-sample cohorts)

| Dataset | Direct-64 non-hallucination | CASR @25% | Delta |
|---|---:|---:|---:|
| TriviaQA | 32.50% | 35.25% | +2.75 percentage points |
| HotpotQA | 25.25% | 27.00% | +1.75 percentage points |
| CommonsenseQA | 81.50% | 81.50% | 0.00 percentage points |

See `historical_exp2/results/STATUS.json` and CSVs for all four step budgets, individual OOF decisions, ablations and policy costs. The paired experiments evaluate a choice between two *independently generated* historical answers rather than continuing one 64-step chain to 128. Historical labels are not valid for fresh generations.

## Fast start (Linux + CUDA GPU)

Install PyTorch compatible with your GPU/CUDA first. In a clean conda environment, use:

```bash
python -m pip install -r requirements.txt
python tests/test_cpu_pipeline.py      # simulated CPU test; does not download any model
bash run.sh smoke                      # 8 freshly generated questions per dataset; checks GPU + datasets + judge
bash run.sh                            # full run; 200 new questions per dataset by default
```

**The actual one-click full pipeline is `bash run.sh`** once dependencies, GPU access and Hugging Face network access are available. The runner downloads public datasets and open-weight model weights on first use. It **resumes** from completed per-question generation and labels if interrupted, and refuses to mix changed protocols into an existing run directory.

It defaults to five datasets: `triviaqa hotpotqa csqa arc_easy sciq` at 200 samples each. On smaller GPUs or to focus on positive-effect datasets:

```bash
CASR_DATASETS="triviaqa hotpotqa" CASR_RUN_NAME=trivia_hotpot_n200 bash run.sh full
```

To run 400 samples per dataset:

```bash
CASR_N=400 CASR_RUN_NAME=full_n400_seed20261123 bash run.sh full
```

To recompute tables **without loading the LLaDA or judge** from an existing run:

```bash
CASR_RUN_NAME=full_n200_seed20261123 bash run.sh analyze
```

### Models and judge

* Generation: [`GSAI-ML/LLaDA-8B-Instruct`](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct), 128 generated tokens, block length 32, independent 64-step and 128-step samples, the same reference sampler used by the shipped scripts.
* CSQA / ARC-Easy / SciQ: deterministic gold-option scoring; **no hallucination judge needed**.
* TriviaQA / HotpotQA: exact gold alias matches count as correct; remaining responses are judged by **local** [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B), with the question, reference answer, aliases and model response. The judge is loaded **after the LLaDA generation process exits**, so one GPU can run both sequentially. No paid API or API key required. Qwen3-8B is a practical verified text-only choice, **not a claim to be the latest or strongest model as of Dec 2026**.
* For a fast, lower-quality/debugging answer-match proxy only: `CASR_JUDGE_MODE=alias bash run.sh smoke`. **Do not report these binary labels as semantic hallucination labels.**

The new judge outputs label **reference-answer correctness**, not a universal annotation of all types of hallucination. Unparseable or ambiguous outputs are labeled unknown (null), retained for audit, and **block final evaluation** rather than being silently marked wrong. For research-quality judgments, audit a random stratified subset and report agreement/human checks if available.

### What happens inside `bash run.sh`

1. `portable/cohort.py`: create fixed, reproducible cohorts from public validation splits, save SHA256-stable IDs and the gold answers in **separate metadata** (not injected into prompts).
2. `portable/generate.py`: run 64 and 128 independent LLaDA generations and save per-step entropy arrays (`runs/.../traces/*.npz`), response and per-request latency, NFE, peak CUDA memory; resume-safe.
3. `portable/label.py`: create **fresh** labels for the new model responses, storing each judge's output and method. Runs Qwen only for open QA responses not matched exactly to gold aliases.
4. `portable/analyze.py`: 4D feature extraction, strict paired joining, grouped outer 5-fold OOF hallucination/error detection, nested-fold risk-benefit routing, 10%/25%/50% compute budgets, historical-moment and late-weighting ablations, per-request 64/128 latency and throughput. If a smoke cohort is too small or single-class for CV, it **skips** CV rather than inventing an AUROC.
5. `portable/package_results.py`: package only CSV/JSON/JSONL summaries for sharing. Does not export `.npz` trajectories, model weights or large caches.

Output after running `bash run.sh`:

```
CASR_RESULTS_full_n200_seed20261123.zip       # small, shareable experimental outputs
runs/full_n200_seed20261123/
  cohort.jsonl
  COHORT_PROTOCOL.json
  GENERATION_PROTOCOL.json
  LABEL_PROTOCOL.json
  pairs/{dataset}/{64,128}.jsonl
  labels/{dataset}/{64,128}.jsonl
  traces/{dataset}/{64,128}/*.npz             # local only; Git-ignored
  analysis/
    detection_64_128.csv
    policy_quality_compute.csv
    four_component_ablation.csv
    system_direct64_direct128.csv
    oof_policy_details.csv
    STATUS.json
```

### System measurement disclaimer

`Direct-64` and `Direct-128` latency, throughput and CUDA peak-memory values are collected **for real** by the generation script. The CASR conditional cost calculated from paired runtimes is a **retrospective replay estimate**, not a full deployed online-controller benchmark, and does not include CPU feature/control overhead. The `Regenerate-all-128` baseline takes 64+128 = **192 NFE**, while `Direct-128` takes only **128 NFE**. A 25% triggered CASR routing policy costs 64+128×0.25 = **96 NFE** before controller overhead.

### Historical results, importantly NOT the new run

`reference_results/` contains **previously measured historical exp2 and ARC/SciQ tables** for teammates studying the paper. They have different cohorts and label protocols from the newly generated runs. Do not combine or report them as direct same-cohort comparisons. In particular, the original 400-sample hallucination annotations can only label their *exact* historical responses and **cannot label newly generated responses**. `paper/` contains an editable historical paper draft and existing figures, not an automatically updated report for the new generation.

### Limitations and implementation notes

- The shipped LLaDA collector is a documented *reference* low-confidence, temperature-0, CFG-0 block sampler and may **not be bitwise/methodologically identical** to the original historical `exp2` sampler. New results must be reported as new-protocol outcomes and not as exact historical replications.
- The binary labels in multiple-choice datasets are *option correctness*. The open QA judge is *semantic match with a reference answer*. Neither is an unqualified hallucination taxonomy.
- OOF selection estimates repair benefits using training-fold 128-step results; it is **offline retrospective evaluation**, not deployed conditional serving. No gold label is used in the generation prompt, and no held-out labels are used in fold-specific controller training.
- Default reference generation uses deterministic greedy reveal, so independent seeds may still produce identical answers and low repair headroom.
- New input datasets and Qwen judgment require network access and adequate GPU memory; CI here verified the **CPU simulated pipeline only**, not a live 8B GPU execution. Use `bash run.sh smoke` on the target machine before a full run.
- Memory and high-frequency entropy-trace logging affect the comparison to optimized production inference. Pin model/data/transformers versions and review licenses before publication.

## Reference materials

`paper/main.pdf`, `paper/main.tex`, `reference_results/*.csv` and `docs/WHY_DLLM_NOT_AR_LLM_DEFENSE.md` are included as convenient **historical** references and the course report starting point. The project code is separate and independent of `dllm-HD`.

**Security:** The user-provided historical `run_config.json` files originally contained an API credential. The packaged configs have the credential removed and private server paths rewritten. The original credential must be revoked/rotated in the provider dashboard before publishing any raw data archives.
