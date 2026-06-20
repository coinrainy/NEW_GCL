# ACR-GCL Gate 0 表示几何诊断结果

**最新版本**：`EXPERIMENT_RESULTS_20260620_182740.md`  
**日期**：2026-06-20  
**范围**：只执行 G0-R010 到 G0-R015；未进入 G0-R016 以后，未进入 M2/M3 主实验。  
**结果目录**：`experiments/acr_gcl/results/gate0_geometry_20260620_102210`

## 完成情况

- 正式 run：30/30 成功。
- 执行模式：全部为 `train+diagnostics`，60 epoch，每 10 epoch 记录一次 embedding diagnostic，并额外记录 epoch 0。
- 输出文件：
  - `summary.csv`：30 个单 run 的最终标量指标。
  - `history.csv`：epoch 0/10/20/30/40/50/60 的动态指标，共 210 行。
  - `group_summary.csv`：按 dataset / run_group / config 聚合。
  - `G0-R010_to_G0-R015_analysis.json`：表示几何小结和相关性。
  - `bridge_summary.json`：结果索引。

## 核心结果

| Dataset | 配置 | test acc | final kNN purity | final cosine gap | endpoint diff cosine | self-confirmation | 说明 |
|---|---:|---:|---:|---:|---:|---:|---|
| Actor | `single_x` | 0.272 | 0.231 | 0.0059 | 0.741 | 0.045 | accuracy 最好 |
| Actor | `single_g` | 0.261 | 0.236 | 0.0039 | 0.862 | 0.080 | kNN purity 最高 |
| Actor | `emb_knn` | 0.269 | 0.231 | 0.0036 | 0.956 | 0.962 | 自确认很高但 acc 不差 |
| Actor | `soft_topk_far005` | 0.265 | 0.233 | 0.0043 | 0.768 | 0.069 | 低自确认但不提升 |
| Actor | `soft_gate_far005` | 0.264 | 0.230 | 0.0023 | 0.820 | 0.070 | 边纯度略高但表示/acc 不升 |
| Chameleon | `emb_knn` | 0.317 | 0.541 | 0.0831 | 0.985 | 0.902 | accuracy 最好 |
| Chameleon | `single_g` | 0.303 | 0.544 | 0.0651 | 0.903 | 0.410 | kNN purity 最高 |
| Chameleon | `soft_topk_far005` | 0.287 | 0.537 | 0.0628 | 0.864 | 0.347 | 明显低于 control |
| Chameleon | `soft_gate_far005` | 0.308 | 0.538 | 0.0672 | 0.932 | 0.444 | 边更纯，但 acc 仍低于 `emb_knn` |

说明：`endpoint diff cosine` 越高，表示跨类 semantic edge 端点在 embedding 空间越近，通常是负向信号。

## 关键判断

- Actor：ACR 的低 self-confirmation 没有带来更好的 final kNN purity、cosine gap 或 accuracy。`soft_gate_far005` 离线边纯度略高，但训练后 kNN purity 反而低于 `single_g`，accuracy 也低于 `single_x`。
- Chameleon：`soft_gate_far005` 在 G0-M1 中边纯度最好，但 G0-M2 中 accuracy 仍低于 `emb_knn`，final kNN purity 也低于 `single_g`。这说明“边更纯”没有稳定转化为“表示更好/分类更好”。
- 全局相关性容易受数据集差异影响；分数据集看，Actor 中 self-confirmation 与 semantic purity 的相关为 -0.358，与 test acc 的相关为 -0.084，说明低 self-confirmation 和好分类明显脱钩。
- Chameleon 中 self-confirmation 与 semantic purity 相关较高（0.810），但与 test acc 只中等相关（0.364），仍不足以支撑 self-confirmation 作为核心有效性证据。

## 当前 Gate 判断

G0-M2 **诊断完成，但结果偏负面**。  
当前证据支持：Actor/Chameleon 上 accuracy 不提升不是单纯因为离线边质量没看清，而是语义边进入训练后没有稳定改善表示；尤其 Actor 上低 self-confirmation 与 semantic correctness / accuracy 脱钩。

这一步不支持直接进入论文主实验。下一步应做最小解耦 smoke，判断问题到底来自 semantic loss、semantic graph message passing，还是二者都无效。

## 下一步命令

```text
[$experiment-bridge](/root/aris_repo/skills/skills-codex/experiment-bridge/SKILL.md) 继续 Gate 0，只实现并运行 G0-R016 到 G0-R019：先在 Actor split0 做 semantic loss 与 message passing 解耦 smoke，实现 semantic_usage_mode={both,loss_only,graph_only,off}，比较 Current both、Loss-only、Graph-only、Original-only 的 accuracy、final kNN purity、same/different cosine gap、semantic endpoint cosine gap 和 loss；不要运行 G0-R020 以后，不进入 M2/M3 主实验。
```
