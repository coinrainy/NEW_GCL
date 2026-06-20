# ACR-GCL 实验追踪表

**日期**：2026-06-18  
**状态说明**：TODO 表示尚未启动；BLOCKED 表示依赖实现或数据；DONE 表示结果已进入日志。  
**最新更新**：2026-06-20，已实现 `soft_gate/soft_topk` 语义边选择和 `overlap_scaled` far loss，并完成 targeted fix 2 的 48/48；Chameleon 31.21、Squirrel 29.55，但 Actor/Cora-50% 仍未过强对照，暂不进入 M2/M3。  

| Run ID | 里程碑 | 目的 | 系统 / 变体 | 数据与划分 | 指标 | 优先级 | 状态 | 备注 |
|---|---|---|---|---|---|---|---|---|
| R001 | M0 | 数据和 split 自检 | 数据加载 + 线性评估 | Cora random 10/10/80 seed0 | Acc、split size | MUST | DONE | Cora 离线加载和随机 10/10/80 split 正常 |
| R002 | M0 | 异配 split 自检 | 数据加载 + 线性评估 | Actor Geom-GCN split0 | Acc、split size | MUST | DONE | Actor Geom-GCN split0 正常 |
| R003 | M0 | 候选边构造自检 | `E union KNN_x(10) union KNN_g(10)` | Cora、Actor | 候选边数、每节点边数 | MUST | DONE | Cora/Actor 候选边和语义边构造正常 |
| R004 | M0 | 基础骨架 sanity | GRACE/GCA backbone | Cora seed0、Actor split0 | Acc、loss 曲线 | MUST | DONE | 20 epoch 基础训练和线性评估跑通 |
| R005 | M1 | 单教师属性对照 | Single-X | Actor、Chameleon、Squirrel，3 splits | Acc、自确认率 | MUST | DONE | 三个异配数据集完成 |
| R006 | M1 | 单教师结构对照 | Single-G | Actor、Chameleon、Squirrel，3 splits | Acc、自确认率 | MUST | DONE | 三个异配数据集完成 |
| R007 | M1 | 当前嵌入近邻对照 | Emb-KNN | Actor、Chameleon、Squirrel，3 splits | Acc、自确认率 | MUST | DONE | 三个异配数据集完成，自确认率最高 |
| R008 | M1 | 随机同边数对照 | Random-SameEdges | Actor、Chameleon、Squirrel，3 splits | Acc、边数 | MUST | DONE | 修复版 M1 中与 ACR 语义边数量基本对齐，不使用 `E_far` |
| R009 | M1 | 最小版主方法 pilot | ACR-GCL-min | Actor、Chameleon、Squirrel，3 splits | Acc、自确认率、时间 | MUST | DONE | 二次 targeted fix 下 Chameleon 31.21、Squirrel 29.55，但 Actor 仍低于 Single-X |
| R010 | M1 | 稀疏图 pilot | ACR-GCL-min + 对照组 | Cora-50% 删边 seeds 0-2 | Acc、自确认率 | MUST | DONE | 二次 targeted fix 下 Cora-50% 最好 51.77，仍低于 Single-X 和旧 ACR 52.14 |
| R011 | M2 | 异源教师消融 | 去掉属性教师 / 去掉结构教师 | Chameleon、Cora-50% | Acc、自确认率 | MUST | TODO | 对应 C2 |
| R012 | M2 | 同源教师消融 | 两教师都来自在线嵌入 | Actor、Squirrel | Acc、自确认率 | MUST | TODO | 检查自确认闭环 |
| R013 | M2 | 停止梯度消融 | 无 stop-gradient | Actor、Cora-50% | Acc、loss 稳定性 | MUST | TODO | 小规模即可，防止浪费 |
| R014 | M2 | 归一化消融 | 原始分数阈值 | Actor、Chameleon、Cora-50% | Acc、边数波动 | MUST | TODO | 检查跨图阈值稳定性 |
| R015 | M2 | 不确定区域消融 | 无 `E_unc` | Actor、Squirrel | Acc、错误强化率 | MUST | TODO | 验证强行分类是否伤害 |
| R016 | M2 | top-k 限制消融 | 不限制候选边 / 不限制语义边 | Cora、Actor | Acc、显存、时间 | MUST | TODO | 回应计算量问题 |
| R017 | M2 | 可疑边处理对照 | 降权 vs 不处理 | Chameleon、Cora-20% 噪声 | Acc、边标签一致率 | MUST | TODO | 推远损失暂不作为默认 |
| R018 | M2 | 小结复跑 | ACR-GCL-min 最优第一版 | B1 最有效的 2 个数据集 | Acc、自确认率 | MUST | TODO | 固定第一版配置 |
| R019 | M3 | 异配主表 | ACR-GCL-min | Actor、Chameleon、Squirrel、Texas、Cornell、Wisconsin | Acc mean±std | MUST | TODO | 10 official splits |
| R020 | M3 | 稀疏主表 | ACR-GCL-min | Cora/CiteSeer/PubMed，25/50/75% 删边 | Acc mean±std | MUST | TODO | seeds 0-9 |
| R021 | M3 | 噪声主表 | ACR-GCL-min | Cora/Chameleon/Squirrel，10/20% 噪声边 | Acc mean±std | MUST | TODO | seeds 0-9 |
| R022 | M3 | 基础骨架对比 | GRACE/GCA | 与 R019-R021 对齐 | Acc mean±std | MUST | TODO | 优先复用已有代码 |
| R023 | M3 | 语义重连强基线 | AFGRL/SUBLIME 或最近似实现 | 与 B1/B2 核心数据集对齐 | Acc、自确认率 | MUST | TODO | 若实现成本高，先核心数据集 |
| R024 | M3 | 近年强基线补充 | EDA-GCL、GRASS、GCL-JAM | 异配图和 Cora 系列 | Acc mean±std | NICE | TODO | 论文级补齐 |
| R025 | M3 | 运行开销表 | ACR-GCL-min vs 强基线 | Actor、Cora、Squirrel | 时间、显存 | MUST | TODO | 防止训练太重质疑 |
| R026 | M3 | 主结果复核 | ACR-GCL-min 最终配置 | 所有主文数据集 | Acc mean±std | MUST | TODO | 写表前锁定配置 |
| R027 | M4 | 时间稳定门控 | ACR-GCL-min + stable gate | Chameleon、Squirrel、Cora-20% 噪声 | Acc、自确认率 | MUST | TODO | `R=2/3` |
| R028 | M4 | 遮蔽一致权重 | ACR-GCL-min + mask consistency | Chameleon、Cora-50% | Acc、时间 | MUST | TODO | 每 10 epoch 检查一次 |
| R029 | M4 | 可疑边推远 | ACR-GCL-min + margin loss | Chameleon、Squirrel | Acc、loss 稳定性 | NICE | TODO | 若伤害结果则删除 |
| R030 | M4 | 全模块版本 | ACR-GCL-full | Chameleon、Squirrel、Cora-20% 噪声 | Acc、时间 | NICE | TODO | 只判断是否值得进主文 |
| R031 | M4 | 简洁性结论 | min vs best optional | B1/B2 核心数据集 | Acc、开销 | MUST | TODO | 决定最终论文方法版本 |
| R032 | M5 | 自确认率曲线 | Emb-KNN、Single-X、Single-G、ACR-GCL-min | Actor、Squirrel | 自确认率曲线 | MUST | TODO | 每 10 epoch 记录 |
| R033 | M5 | 错误强化率曲线 | 同 R032 | Cora-50% 删边、Cora-20% 噪声 | 错误强化率 | MUST | TODO | 标签只用于分析 |
| R034 | M5 | 语义边案例 | ACR-GCL-min vs Emb-KNN | Actor、Squirrel | 边类型、标签一致率 | NICE | TODO | 可做论文图 |
| R035 | M5 | 失败样例分析 | ACR-GCL-min | 最差两个数据集 | 错误类型 | NICE | TODO | 判断方法边界 |
