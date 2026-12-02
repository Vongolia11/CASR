# CASR: real system profiling on TriviaQA and HotpotQA

Source: original `exp2_*_steps64_400/manifest.jsonl` prompts; CASR 25%-max grouped out-of-fold decisions from the final four-feature evaluation.

Benchmark commands: see `README_CN.md` and `run_benchmark.sh`.

Reports 64-step direct, 128-step direct and OOF-decision selective 64+128 execution (measured GPU times, batch=1, same device and backend). Includes mean, P95, question throughput, NFE throughput, GPU allocated and reserved peak, model loading time and feature extraction time. No new model training. The selective route uses saved OOF decisions and does not measure runtime model inference; hence it is a *measured route replay*, not a demonstrated deployed CASR service.

The included historical QA performance scores (`reference/HISTORICAL_QUALITY_400.csv`) come from a separate 400-question exp2 evaluation and cannot be represented as quality measured in this new profiling run. This reference collector's prompts/entropy metrics were not verified feature-identical to the original exp2 collector. If the source manifest has no question text, the script fails rather than silently substituting unrelated questions.
