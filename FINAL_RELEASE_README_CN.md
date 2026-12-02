# CASR 最终 GitHub 移交说明（12/12 真实历史轨迹）

## 推荐上传方式

1. `CASR_GitHub_Repo_Code_Only_12groups.zip` 解压后，内容直接放入 GitHub 仓库根目录。
2. `CASR_GitHub_Exp2_Historical_OneClick_12groups.zip` 可作为 GitHub Release 附件，供队友下载所有历史 NPZ 数据（**不要直接把 ZIP 当成普通 Git 文件提交**）。
3. 如果只想交付给队友一份文件，直接分享全量 ZIP 即可。

## 解压后最短复现

```bash
cd CASR_GitHub_Final_With_Exp2
python -m pip install numpy scipy scikit-learn
bash run_historical.sh
```

不需要 8B 模型、不需要 GPU、不需要 judge。结果写入 `historical_exp2/results/`。

## 三组配对历史结果（400 题/组）

- TriviaQA 32.50% → 35.25%，+2.75 pp
- HotpotQA 25.25% → 27.00%，+1.75 pp
- CommonsenseQA 81.50% → 81.50%，0.00 pp

历史 64 和 128 是**独立生成的两个候选**，策略在旧 64 轨迹上预测是否值得花额外计算得到 128 候选。

**安全：** `run_config.json` 的原始 API 凭据已清理；仍请撤销历史密钥。GitHub 仓库代码包内不含大型 NPZ，不能单独运行历史 CPU 复现，需安装 Release 中的数据包。
