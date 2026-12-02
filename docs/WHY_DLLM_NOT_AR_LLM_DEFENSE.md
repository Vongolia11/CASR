# Oral Defense: Why dLLM rather than an autoregressive LLM? Can CASR transfer?

This note is based on the released CASR four-feature implementation in `casr/features.py` and method description in `docs/METHOD_FOR_FINAL_REPORT_EN.md`. It does not claim results on autoregressive LLMs.

## 20-second English answer (main recommendation)

> Our research question originates from the iterative denoising process of diffusion language models. Unlike standard autoregressive decoding, a dLLM reveals masked tokens over multiple denoising steps, so we can measure residual uncertainty, reveal-time uncertainty, and how that uncertainty evolved before the final answer. CASR is designed to exploit exactly these signals. The broad idea may transfer to autoregressive LLMs, but the features would need to be redefined and evaluated.

## 50-second English answer (if challenged)

> Both autoregressive and diffusion language models can hallucinate, so we are not claiming that this problem is unique to diffusion models. We chose diffusion models because our initial observation was specifically about late-stage uncertainty during iterative denoising. LLaDA and Dream expose a sequence of masked-token prediction and reveal events. That lets us weight later denoising steps and estimate a historical second moment of uncertainty changes. Standard autoregressive models also provide token entropy, but their time axis is the sequence of generated tokens, not repeated denoising of a partially masked response. Therefore, our four original features are diffusion-specific. The general design principles—uncertainty memory and expected-benefit compute allocation—could be adapted to autoregressive models using next-token entropy and an independent revision or resampling step. We did not run that transfer experiment, so we present it as future work rather than a demonstrated capability.

## Chinese answer

dLLM 本身也是语言模型；这里的实际对照是“扩散式语言模型 vs 自回归语言模型”，不是“dLLM vs 所有 LLM”。我们并不是认为只有 dLLM 会幻觉，而是最初观察到的现象发生在**同一回答的多轮去噪/揭示过程中**，因此自然选择 LLaDA 和 Dream。CASR 的 `L`、`R`、`C` 是在剩余 mask、揭示事件与去噪时间上定义的，`V` 则用熵变化的 EMA 二阶矩追踪历史稳定性。普通自回归模型能输出逐 token 熵，却没有完全相同的 mask/reveal 去噪轨迹。

但核心思想并非完全不可推广：晚期加权、历史二阶矩与“是否值得追加计算”的收益决策可以迁移为下一 token 熵、序列风险与再次生成/自我修订的计算分配。只是必须重新设计特征、匹配预算和训练评估，不能把当前结果直接称为 AR LLM 有效。

## Key distinctions for the interview

| Component | Native masked-DLM interpretation | Autoregressive analogue | Current evidence |
|---|---|---|---|
| `L`: late residual entropy | Mean entropy of tokens still masked near the end of denoising | No exact one-to-one; later next-token entropy is a different quantity | DLM only |
| `R`: reveal uncertainty | Entropy when previously masked tokens are revealed | Next-token entropy at a token emission; not the same event | DLM only |
| `C`: commitment gain | Recorded entropy-drop proxy at a reveal step | Requires a new definition, e.g. update in tokenwise uncertainty | DLM only |
| `V`: historical moment | EMA second moment of changes in remaining entropy | EMA moment of next-token entropy changes is implementable | Not evaluated on AR |
| Benefit policy | Predict whether an independent 128-step DLM sample improves a 64-step sample | Predict benefit of an independent AR sample or a revision pass | DLM paired-cache only |

## Common follow-up questions

**Does a normal LLM have entropy?** Yes. Standard AR next-token entropy is accessible from token logits. The difference is the meaning of the temporal axis and the absence of explicit mask/reveal observations; do not claim AR models have no entropy or uncertainty trace.

**Could you just use the same historical moment in an AR LLM?** The recurrence itself works on any scalar sequence. The scientific question is whether the resulting variable predicts factual errors and when another AR generation helps; that is untested.

**Is CASR's current mitigation a dLLM-specific internal correction algorithm?** No. The reported 64-to-128 action is **independent regeneration** after a first 64-step candidate, not continuous refinement of that same trajectory or remasking. What is specifically diffusion-based is the first-run feature extraction and step-budget definition. The selection principle is more general.

**Would using an AR model be a more useful comparison?** It is a reasonable follow-up study for external generality, but this course project tests a targeted inference-time hypothesis using the model family that exposes the needed signal. We do not claim DLM superiority over AR on task accuracy, latency or hallucination rates.

**Does high late entropy prove a hallucination?** No. It is a predictive correlate rather than a proof or causal mechanism, and it does not by itself predict correction benefit. This distinction motivates the separate risk and benefit heads.

## Wording to avoid

- Do not say 'LLMs lack entropy' or 'LLMs cannot inspect intermediate steps.' They do expose logits and activations.
- Do not say 'dLLMs always revise committed tokens.' Masked diffusion decoders differ, and some use monotonic unmasking schedules.
- Do not say 'CASR already works on Llama/GPT.' We have no AR experimental results.
- Do not claim the 128-step candidate continues the original 64-step trajectory. It is a separately generated candidate.

## Ready-to-insert paper sentence

> We choose masked diffusion language models because our measurements are defined over iterative denoising and token-reveal events, rather than over the output positions of autoregressive decoding. Although temporal weighting and uncertainty memory could be adapted to autoregressive models, the present feature definitions and empirical conclusions are specific to diffusion trajectories.
