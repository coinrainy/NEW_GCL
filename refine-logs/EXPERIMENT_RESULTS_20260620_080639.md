# ACR-GCL-min 机制二次 targeted fix 结果

**日期**：2026-06-20  
**结果目录**：`experiments/acr_gcl/results/targeted_fix2_20260620_160639`  
**汇总表**：`experiments/acr_gcl/results/targeted_fix2_20260620_160639/summary.csv`  
**运行范围**：只做 targeted fix；未运行 M2/M3。  
**完成情况**：48/48 个任务完成，returncode 全部为 0。  

## 本轮修正

- 新增 `sem_select_mode`：
  - `soft_topk`：候选先满足 `min(rx, rg) >= candidate_floor`，再按 `soft_score` 每源 top-k。
  - `soft_gate`：候选需满足 `soft_score >= tau_soft` 和 `min(rx, rg) >= candidate_floor`，再按 `soft_score` 每源 top-k。
  - `consensus`：保留上一轮共识式候选，作为兼容模式。
- 新增 `lambda_far_mode=overlap_scaled`：用 teacher overlap 无标签缩放 `lambda_far`，并记录 `effective_lambda_far`。
- targeted runner 改为四个配置：`soft_topk_far005`、`soft_topk_far_adapt`、`soft_topk_no_far`、`soft_gate_far005`。

## 外部审查

Claude MCP 审查通过，未发现 BLOCKING。  
审查确认：`soft_score` 在 `soft_gate` 和 `soft_topk` 中真实参与语义边选择；`sem_select_mode/tau_soft` 全链路接通；`overlap_scaled` 不使用标签，只缩放 far loss；训练无标签泄漏。

非阻塞提醒：
- `soft_topk` 的 `soft_score` 主要通过每源排序生效。
- `overlap_scaled` 是 teacher overlap 越高，far loss 越强；这是可解释设计，但需要记录。
- pilot 中 seed 与 split 绑定，最终论文级方差估计仍需解耦。

## 主要结果

准确率为 mean±std，单位是百分比。

| 数据集 / 任务 | soft_gate_far005 | soft_topk_far005 | soft_topk_far_adapt | soft_topk_no_far | 关键对照最佳 | 结论 |
|---|---:|---:|---:|---:|---:|---|
| Actor | 26.40±0.78 | **26.54±0.73** | 26.47±0.73 | 26.47±0.64 | Single-X 27.19 | 仍未解决 |
| Chameleon | **31.21±2.53** | 29.09±4.14 | 29.53±3.95 | 29.24±3.35 | Emb-KNN 31.36 / Single-G 30.41 | 基本修复，已超 Single-G，接近 Emb-KNN |
| Squirrel | **29.55±1.16** | 29.04±0.83 | 28.43±0.25 | 28.18±0.82 | 旧最佳 28.53 | 明显提升，当前最好 |
| Cora-50% | 48.51±1.66 | 51.52±1.28 | **51.77±1.32** | 51.40±1.53 | Single-X 54.67 / 旧 ACR 52.14 | soft_gate 伤害稀疏图，soft_topk 更稳但仍不够 |

## 机制指标

| 数据集 / 任务 | 最佳配置 | 语义边数 | far 边数 | 自确认率 | 语义边标签一致率 |
|---|---|---:|---:|---:|---:|
| Actor | soft_topk_far005 | 118988 | 7925 | 6.85 | 0.231 |
| Chameleon | soft_gate_far005 | 23536 | 4356 | 44.40 | 0.586 |
| Squirrel | soft_gate_far005 | 53211 | 8937 | 25.50 | 0.403 |
| Cora-50% | soft_topk_far_adapt | 37885 | 4333 | 22.93 | 0.520 |

## 判定

**二次 targeted fix 有效，但仍不建议进入 M2/M3。**

积极信号：
- `soft_gate_far005` 明显修复 Chameleon：29.75 → 31.21，超过 Single-G 30.41，接近 Emb-KNN 31.36。
- `soft_gate_far005` 把 Squirrel 推到 29.55，是当前 pilot 最好结果。
- `soft_topk_far005` 让 Actor 略有改善，且自确认率下降到 6.85。
- `soft_topk_far_adapt` 在 Cora-50% 最稳，说明自适应 far 权重有价值。

主要问题：
- 没有一个统一配置同时覆盖异配图和稀疏图。
- Actor 仍未超过 Single-X，也未超过 Emb-KNN。
- Cora-50% 仍低于 Single-X，且 `soft_gate` 对 Cora-50% 明显有害。
- Chameleon 虽超过 Single-G，但仍略低于 Emb-KNN。

## 下一步建议

暂不进入 M2/M3。下一步应把方法拆成更清晰的统一规则，而不是继续盲目堆参数：

1. 设计一个无标签的模式选择器：当语义边质量 proxy 高但边数较多时用 `soft_gate`，稀疏图或属性教师强时用 `soft_topk`。
2. 或者改成连续权重，而不是 hard 选择：`soft_gate` 不删边，只降低低 `soft_score` 边在 semantic loss 中的权重。
3. 若仍追求一篇方法论文，当前最有希望的故事是“自适应软门控的抗自确认语义重连”，但必须解决 Actor/Cora-50% 的统一性问题。
