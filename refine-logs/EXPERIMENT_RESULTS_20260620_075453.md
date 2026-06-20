# ACR-GCL-min 针对性机制修正结果

**日期**：2026-06-20  
**结果目录**：`experiments/acr_gcl/results/targeted_fix_20260620_154730`  
**汇总表**：`experiments/acr_gcl/results/targeted_fix_20260620_154730/summary.csv`  
**运行范围**：只做 M1 失败后的 targeted fix；未运行 M2/M3。  
**完成情况**：24/24 个任务完成，returncode 全部为 0。  

## 本轮机制修正

- `fusion_alpha` 默认从固定 0.5 改为 `adaptive_global`：根据 feature teacher 与 structure teacher 的 top-k 相似度均值自动计算 `effective_fusion_alpha`。
- `E_far` 默认从无差别远程正样本改为 `far_mode=mutual_x`：只保留 feature teacher 双向近邻中的远程正样本，减少 Chameleon 上低质量跨类拉近。
- 新增 `far_mode=off` 对照，用来判断 `E_far` 本身是否拖累性能。
- 新增 `run_targeted_fix.py`，只跑 `adaptive_mutual_far` 与 `adaptive_no_far` 两个 `ACR-GCL-min` 配置。

## 外部审查

Claude MCP 审查成功，未发现 BLOCKING。

非阻塞提醒：
- `effective_fusion_alpha` 当前主要影响语义边 top-k 排序，不直接改变候选 mask。
- `mutual_x` 约束较严，需要核对 `far_edges` 是否非零；本轮结果中 `far_edges` 非零，Chameleon 平均约 4356 条。
- 训练未使用标签；标签只用于 Cora stratified split、边标签一致率诊断和线性评估。

## targeted 结果

准确率为 mean±std，单位是百分比。

| 数据集 / 任务 | adaptive_mutual_far | adaptive_no_far | 上一版 ACR | 关键对照最佳 | 结论 |
|---|---:|---:|---:|---:|---|
| Actor | 26.40±1.02 | 26.38±0.86 | 26.56 | Single-X 27.19 | 无改善 |
| Chameleon | 29.75±2.79 | 28.80±1.49 | 28.29 | Emb-KNN 31.36 / Single-G 30.41 | 明显修复，但仍未追上最佳对照 |
| Squirrel | **28.53±0.60** | 27.92±0.63 | 28.15 | 旧最佳 ACR 28.15 | 进一步提升，目前最好 |
| Cora-50% | 51.95±2.07 | 51.54±2.16 | 52.14 | Single-X 54.67 | 保持较强，但略低于上一版 ACR |

## 机制指标

| 数据集 / 任务 | effective alpha | mutual_far 边数 | mutual_far 标签一致率 | 自确认率 |
|---|---:|---:|---:|---:|
| Actor | 0.652 | 7925 | 0.282 | 9.25 |
| Chameleon | 0.235 | 4356 | 0.202 | 34.50 |
| Squirrel | 0.262 | 8937 | 0.230 | 19.24 |
| Cora-50% | 0.440 | 4333 | 0.593 | 27.79 |

## 判定

**targeted fix 有效，但 M1 continuation gate 仍未完全通过。**

积极信号：
- Chameleon 从 28.29 提升到 29.75，说明自适应融合和 mutual `E_far` 确实缓解了上一版的退化。
- `adaptive_mutual_far` 在 Chameleon、Squirrel、Cora-50% 都高于 `adaptive_no_far`，说明收紧后的 `E_far` 仍有正贡献。
- Squirrel 进一步提升到 28.53，是当前 pilot 中最好的 Squirrel 结果。

剩余问题：
- Chameleon 仍低于 `Single-G` 和 `Emb-KNN`。
- Actor 没有改善，仍低于 `Single-X`。
- Cora-50% 略低于上一版 ACR，也明显低于 `Single-X`。
- 自适应 alpha 只影响排序，不影响候选 mask，下一轮可以考虑让融合分数也参与候选资格判定。

## 下一步建议

暂不进入 M2/M3。下一步应做更小的机制二次修正：

1. 让 `soft_score` 参与 `sem_mask`，例如加入 `soft_score >= tau_soft` 或每源按 soft_score 直接 top-k，不再用 `max/min` 先筛。
2. 对 `E_far` 使用更小或按数据自适应的 `lambda_far`，尤其是 Actor。
3. 保留 `adaptive_mutual_far` 作为当前最好候选，但不要声明已通过 B1。
