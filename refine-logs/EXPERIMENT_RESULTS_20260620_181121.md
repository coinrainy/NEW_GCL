# ACR-GCL Gate 0 离线边质量审计结果

**最新版本**：`EXPERIMENT_RESULTS_20260620_181121.md`  
**日期**：2026-06-20  
**范围**：只执行 G0-R004 到 G0-R009；未进入 G0-R010 以后，未进入 M2/M3 主实验。  
**结果目录**：`experiments/acr_gcl/results/gate0_edge_audit_20260620_100627`

## 完成情况

- 正式 run：42/42 成功。
- 执行模式：全部为 `candidate_sanity`，没有训练主实验。
- 输出文件：
  - `summary.csv`：42 个单 run 标量指标。
  - `group_summary.csv`：按 dataset / run_group / config 聚合。
  - `score_bins.csv`：soft-score 分桶纯度。
  - `G0-R009_analysis.json`：边质量小结与 proxy 相关性。
  - `bridge_summary.json`：结果索引。

## 核心结果

| Dataset | 配置 | semantic label consistency | cross-class rate | avg semantic degree | 说明 |
|---|---:|---:|---:|---:|---|
| Actor | 原图边 | 0.217 | 0.783 | - | 原图强异配 |
| Actor | best control: `single_x` | 0.240 | 0.760 | 15.81 | 控制组最佳 |
| Actor | highest-purity ACR: `soft_gate_far005` | 0.243 | 0.757 | 5.36 | 只比 control 高 0.0035，但覆盖降到约三分之一 |
| Chameleon | 原图边 | 0.230 | 0.770 | - | 原图强异配 |
| Chameleon | best control: `single_g` | 0.536 | 0.464 | 12.70 | 结构教师本身已经很强 |
| Chameleon | highest-purity ACR: `soft_gate_far005` | 0.586 | 0.414 | 10.34 | 比 control 高 0.050，覆盖略低 |
| Squirrel | `soft_topk_far005` | 0.348 | 0.652 | 15.00 | 阳性参照 |
| Squirrel | `soft_gate_far005` | 0.403 | 0.597 | 10.23 | gate 提高纯度但删边 |

## score-bin 诊断

- Actor 的最高 soft-score bin 平均纯度只有 0.252，说明高分候选边仍然大多跨类。
- Chameleon 的最高 soft-score bin 平均纯度为 0.609，说明 soft-score 在 Chameleon 上确实能区分更可靠的语义边。
- Squirrel 的最高 soft-score bin 平均纯度为 0.365，弱于 Chameleon，但 gate 仍有一定筛边效果。

## G0-R009 小结

- Actor：ACR 的边纯度增益非常小，且主要靠 soft gate 大幅减少边数换来；这支持“Actor 上低 self-confirmation 不等于语义正确”。
- Chameleon：soft gate 有真实边质量收益，且不是随机现象；但仍要检查这些更纯的边进入训练后是否提升表示几何和 accuracy。
- proxy 相关性：`candidate_bin4_fraction` 与 purity 的 Spearman 相关为 0.796（n=18），`teacher_overlap` 为 0.744（n=18）；这说明无标签 proxy 有一些信号，但还不能直接作为 mode selector。

## 当前 Gate 判断

G0-M1 **诊断通过**：已经能解释 Actor/Chameleon 的一部分差异。  
但它**不支持直接进入论文主实验**：Actor 仍缺少有意义的边质量改进，Chameleon 需要训练动态验证。

## 下一步命令

```text
[$experiment-bridge](/root/aris_repo/skills/skills-codex/experiment-bridge/SKILL.md) 继续 Gate 0，只实现并运行 G0-R010 到 G0-R015：基于当前离线边质量审计结果，做 Actor/Chameleon 的表示几何诊断，比较 Single-X、Single-G、Emb-KNN 与 ACR soft_topk_far005、soft_gate_far005 的 final kNN purity、same/different cosine gap、semantic endpoint cosine gap 和 self-confirmation vs purity；只跑训练动态诊断，不进入 G0-R016 以后，也不进入 M2/M3 主实验。
```
