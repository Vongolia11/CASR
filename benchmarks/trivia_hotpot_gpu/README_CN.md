# CASR | TriviaQA + HotpotQA GPU 系统 Benchmark（专用补实验）

这份是**直接补 26MSGAI 课程系统性能实验**的独立代码包，不改 CASR 方法、不跑 ARC-Easy/SciQ、不下载数据集。

## 一键运行

假设项目原来在 `$PROJECT_ROOT`，已有：

- `CASR_Final_Required_Experiments/casr/llada_trace_backend.py`：之前已经用过的 LLaDA 参考采样器
- `outputs/exp2_tqa_steps64_400/manifest.jsonl`、`outputs/exp2_hotpotqa_steps64_400/manifest.jsonl`：原始题目
- `outputs/casr_final_missing_n200/mitigation_64/triviaqa_oof_details.jsonl` 和 `hotpotqa_oof_details.jsonl`：冻结的四维 CASR 分组 OOF 决策

```bash
cd $PROJECT_ROOT
unzip -oq CASR_Trivia_Hotpot_System_Bench.zip
conda activate tracesteer
export PYTHONNOUSERSITE=1

# 先测试脚本（纯 CPU，不加载模型）
python CASR_Trivia_Hotpot_System_Bench/tests/test_cpu.py

# 正式测试每数据集 24 条题：默认真实 64/128 和按 CASR 历史决策选择性执行
PYTHONNOUSERSITE=1 bash CASR_Trivia_Hotpot_System_Bench/run_benchmark.sh "$PWD" 24
```

你也可以将 `24` 改为 `8`（GPU 冒烟测试）或 `40`（更稳定的计时统计）。脚本从历史 `exp2` 缓存 manifest **自动提取真实 TriviaQA/HotpotQA 问题**，从最终四维 CASR 的 OOF 文件读取 `CASR_25` 触发决策。随机抽样先冻结 cohort，不根据标签、运行时间挑题。它从不把 gold 答案放入 prompt。

**注意：** 先用 `8` 做测试后，正式的 `24` 将生成新的独立子目录，彼此不会覆盖。

## 三类实测策略

| 策略 | 实际执行 | 数学 NFE |
|---|---|---|
| Direct-64 | 每题一次 64-step | 64 |
| Direct-128 | 每题一次 128-step | 128 |
| CASR-OOF-route-replay | 先 64-step；历史冻结 OOF 决策为真时，另做完整 128-step | `64+128 × 实际触发比例` |

**第三种策略确实执行了条件生成并计时**，但其路由决定是**历史 grouped OOF 文件读取**，不是在本轮 Benchmark 中重新训练并在线预测。脚本会额外计算四维轨迹特征的 CPU 时间，但未包含完整控制器推理/数据服务开销。应在报告中称为 **measured policy-decision replay runtime**，不要叫作完整在线部署加速。

另一个边界是现有采样器 `casr.llada_trace_backend.go` 属于独立参考实现（每一步记录 entropy），没有证明与原始 `exp2` 推理的 prompt/特征绝对一致。**Benchmark 只支持系统开销分析，不用于替换历史幻觉检测/抑制的 AUROC 与正确率。**

## 输出

`outputs/casr_trivia_hotpot_benchmark_n24/`：

- `questions/*.jsonl`：实际冻结的题目与是否触发，便于审核
- `triviaqa/gpu_samples.csv`、`hotpotqa/gpu_samples.csv`：每题原始耗时、NFE、显存
- `*/gpu_summary.csv`：mean、median、P95 latency、serial questions/s、NFE/s、峰值 CUDA allocated/reserved (GiB)
- `*/run_protocol.json`：模型、设备、生成配置、测量边界
- `results/CASR_SYSTEM_RESULTS.md` / `.csv`：可贴课程报告的两数据集系统表

最终上传**唯一一个**：

```
$PROJECT_ROOT/CASR_TRIVIA_HOTPOT_GPU_BENCH_RESULTS.zip
```

## 可直接用于论文的质量基准（不来自本次计时）

之前相同 `exp2` 400 条历史样本的四维 CASR 结果：

| 质量指标 | TriviaQA | HotpotQA |
|---|---:|---:|
| Direct-64 非幻觉率 | 32.50% | 25.25% |
| Direct-128 非幻觉率 | 36.25% | 25.75% |
| CASR-25% 非幻觉率 | 35.25% | 27.00% |
| CASR-25% 平均策略 NFE | 96 | 96 |

**注意**上述质量和 NFE 来自 400 条历史样本，系统 Benchmark 是随机挑选的少量样本，不是本次 Benchmark 的质量重估。最终论文中注明：`quality measured on original exp2 cohort; runtime on a fixed subsample using reference sampler and OOF-decision replay`。

## 为什么不优先测 tokens/s

LLaDA 每一步可能并行揭示多个位置；`questions/s` 和 `NFE/s` 是较清楚的性能指标。脚本不把固定 `gen_length=128` 当成标准自回归输出 token 数。

## 失败排查

- 找不到问题：先执行 `head -n 1 outputs/exp2_tqa_steps64_400/manifest.jsonl` 检查里面是否有完整 `question` 字段；脚本不使用假造示例题。
- OOF 文件缺失：确认之前 `cached 200` 的输出是否位于 `outputs/casr_final_missing_n200/mitigation_64/`。
- 没有 CUDA：需要在有 GPU 资源的节点运行。
- 模型下载受限：使用本地 Hugging Face 缓存，或提前在 GPU 节点配置 HF_TOKEN。脚本没有自动 pip 安装步骤，避免破坏 `tracesteer` Conda 依赖。
- GPU 中断：完成的某一数据集会自动跳过。未完成的数据集会保存 `gpu_samples_partial.csv`，但重新运行当前数据集会重新开始，保证统计一致。
