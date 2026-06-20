# ACR-GCL Gate 0 解耦 smoke 结果

**最新版本**：`EXPERIMENT_RESULTS_20260620_184447.md`  
**日期**：2026-06-20  
**范围**：只执行 G0-R016 到 G0-R019；未进入 G0-R020 以后，未进入 M2/M3 主实验。  
**结果目录**：`experiments/acr_gcl/results/gate0_decouple_smoke_20260620_104337`

## 完成情况

- 正式 run：4/4 成功。
- 数据集：Actor split0。
- 执行模式：`train+diagnostics`，60 epoch，每 10 epoch 记录一次 embedding diagnostic。
- 为隔离 semantic loss 与 message passing，本批次统一关闭 `E_far`：`far_mode=off`、`lambda_far=0.0`。

## 四种模式

| Run | 模式 | semantic graph | semantic loss | test acc | final kNN purity | cosine gap | endpoint diff cosine | final loss sem |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| G0-R016 | Current both | 是 | 是 | 0.263 | 0.231 | 0.0060 | 0.741 | 8.481 |
| G0-R017 | Loss-only | 否 | 是 | 0.266 | 0.234 | 0.0062 | 0.824 | 8.728 |
| G0-R018 | Graph-only | 是 | 否 | 0.259 | 0.229 | 0.0048 | 0.794 | 0.000 |
| G0-R019 | Original-only | 否 | 否 | 0.266 | 0.234 | 0.0054 | 0.843 | 0.000 |

说明：`endpoint diff cosine` 越高，表示跨类 semantic edge 端点在 embedding 空间越近，通常是负向信号。

## 关键比较

- `Loss-only - Current both` accuracy：+0.0026。
- `Graph-only - Current both` accuracy：-0.0046。
- `Original-only - Current both` accuracy：+0.0033。
- `Loss-only - Original-only` accuracy：-0.0007，几乎无差别。
- `Graph-only - Original-only` accuracy：-0.0079。

## 当前解释

Actor split0 上，semantic graph message passing 是更可疑的伤害源：`graph_only` 最差，`both` 也低于 `original_only`。  
semantic loss 单独使用没有明显收益，`loss_only` 与 `original_only` 几乎持平，说明当前 semantic positives 作为 loss 信号也没有提供可靠增益。

因此，G0-R016 到 G0-R019 的 smoke 不支持继续把 semantic edges 同时放进 message graph 和 semantic loss。若继续探索，优先方向应是：不让语义边直接进 message graph，或者先重新设计语义边/目标，而不是扩大当前 `both` 配置。

## 当前 Gate 判断

G0-M3 smoke **完成，结果偏负面**。  
这一步给出了更明确的失败定位：当前 Actor 上的 semantic graph message passing 可能污染分类表示；semantic loss 单独使用也没有明显正贡献。

## 下一步命令

```text
[$result-to-claim](/root/aris_repo/skills/skills-codex/result-to-claim/SKILL.md) 基于 ACR-GCL 当前 Gate 0 的 G0-R004 到 G0-R019 全部结果，重新判断方法论文 claim 是否仍被支持：重点评估低 self-confirmation、边纯度提升、表示几何、semantic loss/message passing 解耦四条证据链，判断是否继续推进 ACR-GCL、收窄为诊断/负结果论文，还是停止该方法路线。
```
