> **本 ZIP 是 GitHub 纯代码包，不包含 4800 份历史 `.npz` 和原始标签。** 若要执行 `bash run_historical.sh`，请从 `CASR_GitHub_Exp2_Historical_OneClick_12groups.zip` 恢复 `data/` 目录；全新 GPU 实验 `bash run.sh smoke/full` 不依赖历史数据。

# CASR GitHub 复现实验包（**包含真实历史轨迹与标签**）

当前打包的原始 `exp2` 数据：**12/12 组，每组 400 条，共 4,800 份真实去噪轨迹**；包含 TriviaQA / HotpotQA / CommonsenseQA 各自的 16、32、64、128 步历史回答、原始 `hallucination.label`、`entropy/*.npz`。全部经过 ZIP、样本 ID、64/128 配对一致性检查。**无需重新生成、无需 GPU、无需调用 judge** 即可复现历史数值。

## 已有结果一键复现（CPU，无需 LLaDA/Judge）

```bash
pip install numpy scipy scikit-learn
bash run_historical.sh
```

输出：`historical_exp2/results/`，含三数据集全部 16/32/64/128 步的四维 CASR 检测、64→128 独立候选选择性重生成、消融和逐样本 OOF 决策。

历史配对抑制结果：TriviaQA **+2.75 pp**、HotpotQA **+1.75 pp**、CommonsenseQA **0.00 pp**，均来自每数据集 400 条题目。

## 完整性与注意事项

- 所有 **12/12** 个历史数据组均已包含，无需再补 `exp2_commonsenseqa_steps64_400.zip`。
- 历史标注仅适用于与其对应的**原始生成答案**，队友新生成的答案需要新标注；不要混用历史标签与新轨迹。
- `bash run.sh`（无参数）默认执行历史 CPU 复现；`bash run.sh smoke` 在 GPU 上测试新生成；`bash run.sh full` 执行新实验。`README.md` 给出依赖和运行协议。
- 仓库主目录 `data/ARCHIVE_AUDIT.json` 记录每组输入 ZIP 的 SHA256，`FILE_MANIFEST_SHA256.txt` 记录发布后的每个文件 SHA256。

## 队友从零生成与实验迭代

此仓库**同时支持** `bash run.sh smoke` / `bash run.sh` 完整的新 GPU 生成 → 新答案标注 → 新四维特征 → 检测与消融流程。历史轨迹和标签仅用于原始 `exp2` 的 CPU 复现，**不可直接用于新生成答案**。新流程使用公开数据集以及本地开源 judge；依赖和注意事项请见 `README.md`。

## 上传 GitHub

`data/` 含数千个小 `.npz` 文件，不含模型权重；建议将 GitHub 仓库专注代码、论文和结果，轨迹打包为 Release 附件（不要把整份数百 MB ZIP 当作普通源码文件上传）。如要把所有历史 NPZ 提交进 Git，请注意仓库大小和推送限制。上层全量 ZIP 是方便下载与转交的交接包，不是已经推送到 GitHub 的仓库。

**公开发布安全提醒：** 原始历史 `run_config.json` 曾包含 API 密钥，本压缩包已移除凭据并清理服务器绝对路径。请在服务商后台撤销/更换原密钥，不要把未经脱敏的原始 exp2 ZIP 上传公开仓库。
