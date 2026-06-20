# ACR-GCL 初始实验结果

**日期**：2026-06-20  
**范围**：仅执行 `M0 sanity` 与 `M1 pilot`，未全量部署 M2-M5。  
**计划**：`refine-logs/EXPERIMENT_PLAN.md`  
**结果目录**：`experiments/acr_gcl/results/bridge_m0_m1_20260620_065301/`  
**汇总表**：`experiments/acr_gcl/results/bridge_m0_m1_20260620_065301/summary.csv`

## 执行状态

M0 和 M1 共完成 66/66 个任务。

- M0：通过。数据加载、Geom-GCN split、Cora 随机 split、候选边构造、基础训练闭环均可运行。
- M1：完成。所有变体都跑通，包括 `Single-X`、`Single-G`、`Emb-KNN`、`Random-SameEdges`、`ACR-GCL-min`。
- 外部代码审查：初次 Claude MCP 524 超时；短 prompt 重试成功，结论为无阻塞问题。
- 中途问题：`R008_squirrel_s0` 曾因高维逐边打分 OOM；已改为分块打分，并从失败点 resume 完成。

## M0 结果

| Run | 结果 |
|---|---|
| R001 | Cora 离线加载成功，2708 节点、10556 有向边、1433 维特征，随机 10/10/80 split 正常 |
| R002 | Actor 加载成功，7600 节点、53318 有向边、932 维特征，Geom-GCN split0 正常 |
| R003 Cora | 候选边 73440，语义边 2452，语义边标签一致率 89.80% |
| R003 Actor | 候选边 254046，语义边 1618，语义边标签一致率 24.85% |
| R004 Cora | 基础图对比 20 epoch 跑通，test acc 34.64% |
| R004 Actor | 基础图对比 20 epoch 跑通，test acc 26.38% |

## M1 准确率汇总

数值为 3 个 split / seed 的 `test_acc` 均值，单位为百分比。Cora 是 50% 删边版本。

| Dataset | ACR-GCL-min | Single-X | Single-G | Emb-KNN | Random-SameEdges | Base |
|---|---:|---:|---:|---:|---:|---:|
| Actor | 27.43 | 27.19 | 26.12 | 27.00 | 26.47 | 26.38 |
| Chameleon | 31.07 | 30.19 | 30.63 | 31.58 | 32.09 | - |
| Squirrel | 27.47 | 23.47 | 28.40 | 27.19 | 27.28 | - |
| Cora-50% | 45.43 | 54.67 | 38.78 | 51.68 | 36.79 | 34.64 |

## M1 自确认率汇总

数值为新增语义边与当前嵌入近邻重复的比例，单位为百分比。越低越符合“抗自确认”主张。

| Dataset | ACR-GCL-min | Single-X | Single-G | Emb-KNN | Random-SameEdges |
|---|---:|---:|---:|---:|---:|
| Actor | 8.49 | 4.47 | 8.03 | 96.15 | 0.28 |
| Chameleon | 47.35 | 5.92 | 40.91 | 90.40 | 0.62 |
| Squirrel | 22.43 | 1.87 | 25.32 | 92.25 | 0.30 |
| Cora-50% | 90.52 | 12.20 | 23.95 | 98.02 | 1.96 |

## 停机门槛判断

原计划的 M1 通过标准是：

1. `ACR-GCL-min` 在至少 3/4 个设置中优于 `Single-X`、`Single-G` 和 `Emb-KNN`。
2. Cora-50% 删边版不低于基础骨架。
3. 自确认率低于 `Emb-KNN`，且收益不是单纯来自加边数量。

实际判断：

| 条件 | 结果 |
|---|---|
| 至少 3/4 设置优于 Single-X、Single-G、Emb-KNN | 未通过。只有 Actor 明确最好；Chameleon 输给 Emb-KNN 和随机同边数；Squirrel 输给 Single-G；Cora-50% 输给 Single-X 和 Emb-KNN |
| Cora-50% 不低于基础骨架 | 通过。45.43% 高于 base 34.64% |
| 自确认率低于 Emb-KNN | 通过但不充分。四个设置都低于 Emb-KNN，但 Cora-50% 仍高达 90.52% |
| 收益不是单纯来自加边数量 | 未充分支持。Chameleon 上随机同边数更高，说明当前语义边策略未稳定胜过简单加边 |

## 结论

当前 `ACR-GCL-min` **不应直接进入 M2/M3 全量部署**。

更准确的判断是：实现管线已经跑通，抗自确认指标相对 `Emb-KNN` 有下降，但准确率证据不够，尤其是 Cora-50% 和 Chameleon 暴露出当前教师和边选择策略还不稳。

## 主要问题

1. **Cora-50% 上属性教师单独明显更强**：`Single-X` 为 54.67%，`ACR-GCL-min` 为 45.43%。说明双教师交集过于保守或结构教师在缺边图上引入了错误过滤。
2. **Chameleon 上随机同边数更强**：`Random-SameEdges` 为 32.09%，`ACR-GCL-min` 为 31.07%。说明当前语义边选择还没有稳定超过简单结构扰动。
3. **Squirrel 上结构教师单独更强**：`Single-G` 为 28.40%，`ACR-GCL-min` 为 27.47%。说明双教师交集可能删掉了有用结构信号。
4. **Cora-50% 自确认率仍很高**：`ACR-GCL-min` 为 90.52%，虽然低于 `Emb-KNN` 的 98.02%，但仍不足以支撑强“抗自确认”叙事。

## 建议下一步

不要继续跑 M2/M3 主表。建议先修正 M1 机制后重跑 pilot：

1. 把 `ACR-GCL-min` 的双高交集改成可控软融合，而不是硬交集。
2. 对 `E_far` 单独加远程正样本损失，而不是只依赖 `E_sem`。
3. 让 `A_sem` 的每节点边数与 `Single-X`、`Single-G` 对齐，避免因过稀导致性能下降。
4. 在 Cora-50% 上临时降低结构教师权重，检查结构教师是否是负迁移来源。
5. 重跑 M1，不进入 M2/M3，直到至少 3/4 设置超过单教师和 `Emb-KNN`。

## 工作产物

- 实现代码：`experiments/acr_gcl/acr_gcl_pilot.py`
- 编排脚本：`experiments/acr_gcl/run_m0_m1.py`
- 汇总 CSV：`experiments/acr_gcl/results/bridge_m0_m1_20260620_065301/summary.csv`
- 单 run JSON：`experiments/acr_gcl/results/bridge_m0_m1_20260620_065301/*.json`
- 代码审查：`refine-logs/EXPERIMENT_CODE_REVIEW.md`
