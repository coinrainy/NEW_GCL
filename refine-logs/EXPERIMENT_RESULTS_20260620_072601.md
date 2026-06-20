# ACR-GCL-min 机制修复后 M1 重跑结果

**日期**：2026-06-20  
**结果目录**：`experiments/acr_gcl/results/bridge_m1_soft_20260620_072601`  
**汇总表**：`experiments/acr_gcl/results/bridge_m1_soft_20260620_072601/summary.csv`  
**运行范围**：只重跑 M1；未运行 M2/M3。  
**完成情况**：60/60 个训练任务完成，returncode 全部为 0。  

## 本轮修复

- `ACR-GCL-min` 的语义边从“双教师硬交集”改为“双教师软融合 top-k”：对 feature teacher 与 structure teacher 的 source-wise percentile 分数做加权融合，再按源节点取 top-k。
- 新增 `E_far` 远程正样本损失：feature teacher 高分、structure teacher 低分、且非原始图边的节点对被作为额外正样本拉近。
- `random_same` 改为与 `ACR-GCL-min` 近似同数量的随机语义边对照，并且不使用 `E_far`。
- `run_m0_m1.py` 新增 `--only_m1`，本轮只跑 M1。

## 外部审查

Claude MCP 文件级审查通过，未发现 BLOCKING 问题。  
审查提醒的主要非阻塞点是：`E_far` 当前按“远程正样本”方向拉近，这是本轮明确想要的设计；`random_same` 边数为近似匹配而非逐条严格相等。

## 主要结果

准确率为 mean±std，单位是百分比。

| 数据集 / 任务 | ACR-GCL-min | Single-X | Single-G | Emb-KNN | Random-Same | 结论 |
|---|---:|---:|---:|---:|---:|---|
| Actor | 26.56±1.10 | **27.19±1.25** | 26.12±1.19 | 26.86±1.03 | 26.36±0.79 | ACR 未超过最佳对照 |
| Chameleon | 28.29±2.28 | 30.19±2.82 | 30.41±3.94 | **31.36±4.74** | 29.68±3.41 | ACR 退化，需要重点修 |
| Squirrel | **28.15±1.26** | 23.47±2.76 | 27.41±1.54 | 27.03±4.10 | 24.24±2.57 | ACR 当前最好 |
| Cora-50% | 52.14±1.99 | **54.67±1.53** | 38.78±1.98 | 51.69±3.91 | 45.82±4.46 | ACR 明显优于随机同边和 Emb-KNN，但未超过 Single-X |

## 自确认率

`ACR-GCL-min` 的自确认率明显低于 `Emb-KNN`，说明外源教师确实减少了在线嵌入自我闭环。

| 数据集 / 任务 | ACR-GCL-min | Emb-KNN |
|---|---:|---:|
| Actor | 9.28 | 96.15 |
| Chameleon | 31.83 | 90.23 |
| Squirrel | 17.50 | 92.08 |
| Cora-50% | 27.77 | 98.00 |

## 与上一版 ACR-GCL-min 对比

| 数据集 / 任务 | 旧版准确率 | 新版准确率 | 变化 | 旧版自确认率 | 新版自确认率 |
|---|---:|---:|---:|---:|---:|
| Actor | 27.43 | 26.56 | -0.88 | 8.49 | 9.28 |
| Chameleon | 31.07 | 28.29 | -2.78 | 47.35 | 31.83 |
| Squirrel | 27.47 | 28.15 | +0.67 | 22.43 | 17.50 |
| Cora-50% | 45.43 | 52.14 | +6.70 | 90.52 | 27.77 |

## 判定

**M1 continuation gate：未完全通过。**

积极信号：
- 语义边数量已经和 `Single-G`、`Random-Same` 对齐，不再是硬交集导致的过少边。
- `E_far` 后，Cora-50% 大幅改善，Squirrel 成为当前最好。
- ACR 相比 `Emb-KNN` 大幅降低自确认率。
- ACR 相比 `Random-Same` 在 Actor、Squirrel、Cora-50% 三个任务更好，说明不只是边数量带来的收益。

主要问题：
- Chameleon 明显退化，低于所有非随机主对照。
- Actor 没有超过 `Single-X` 或 `Emb-KNN`。
- Cora-50% 仍低于 `Single-X`，说明属性教师单独已经很强，当前融合策略还不够优。

## 下一步建议

暂不进入 M2/M3 全量主表。下一步应先做小范围机制修正：

1. 在 Chameleon 上检查 `E_far` 是否过度拉近跨类远程边。
2. 尝试让 `fusion_alpha` 按数据自适应，而不是固定 0.5。
3. 对 `E_far` 加置信权重或 curriculum，只在语义边一致性较高时启用。
4. 把 `Single-X` 作为强下界，要求 ACR 至少在稀疏图上稳定超过它，才进入 M2。
