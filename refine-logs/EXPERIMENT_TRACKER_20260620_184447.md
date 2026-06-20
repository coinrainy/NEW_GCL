# ACR-GCL Gate 0 实验追踪表

**日期**：2026-06-20  
**范围**：只做 Gate 0 因果链验证。Actor/Chameleon 优先；Squirrel/Cora-50% 只作为参照。  
**状态说明**：TODO 表示尚未启动；BLOCKED 表示依赖代码扩展；DONE 表示结果已进入日志。  
**最新更新**：2026-06-20，G0-R016 到 G0-R019 解耦 smoke 已完成 4/4；结果偏负面，semantic graph message passing 是 Actor split0 上更可疑的伤害源，semantic loss 单独使用也没有明显增益。  
**硬约束**：不进入 G0-R020 以后，不跑 10 splits 主表，不做强基线矩阵，不进入 M2/M3 主实验。

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| G0-R001 | G0-M0 | 扩展离线边诊断 | `candidate_sanity+` | Actor split0 | edge purity、class degree、score-bin purity | MUST | DONE | 结果目录 `gate0_smoke_20260620_095103`；Actor semantic purity 0.231 vs original 0.217 |
| G0-R002 | G0-M0 | 复现旧 candidate 字段 | `candidate_sanity+` | Actor/Chameleon split0 | candidate_edges、semantic_edges、teacher_overlap | MUST | DONE | 旧字段保留；Chameleon semantic purity 0.497，high score bin purity 0.609 |
| G0-R003 | G0-M0 | 增加训练动态诊断 | `train+diagnostics` | Actor split0 | kNN purity、same/diff cosine gap | MUST | DONE | 20 epoch smoke；self-confirmation 0.0927，final kNN purity 0.233，cosine gap 0.0034 |
| G0-R004 | G0-M1 | 离线边质量审计 | Single-X / Single-G / Emb-KNN | Actor splits 0-2 | label consistency、cross-class rate | MUST | DONE | Actor best control `single_x` purity 0.240，avg degree 15.81 |
| G0-R005 | G0-M1 | 离线边质量审计 | ACR soft_topk / soft_gate / no_far | Actor splits 0-2 | purity、coverage、class imbalance | MUST | DONE | `soft_gate_far005` purity 0.243，仅比 control 高 0.0035，但 avg degree 降至 5.36 |
| G0-R006 | G0-M1 | 离线边质量审计 | Single-X / Single-G / Emb-KNN | Chameleon splits 0-2 | label consistency、cross-class rate | MUST | DONE | Chameleon best control `single_g` purity 0.536，avg degree 12.70 |
| G0-R007 | G0-M1 | 离线边质量审计 | ACR soft_topk / soft_gate / no_far | Chameleon splits 0-2 | purity、coverage、class imbalance | MUST | DONE | `soft_gate_far005` purity 0.586，比 control 高 0.050，avg degree 10.34 |
| G0-R008 | G0-M1 | 阳性参照审计 | ACR soft_gate / soft_topk | Squirrel splits 0-2 | purity、coverage、teacher_overlap | NICE | DONE | Squirrel `soft_gate_far005` purity 0.403，`soft_topk_far005` purity 0.348 |
| G0-R009 | G0-M1 | 边质量小结 | analysis script | Actor/Chameleon | proxy vs purity correlation | MUST | DONE | 结果目录 `gate0_edge_audit_20260620_100627`；G0-M1 诊断通过，下一步应做 G0-R010 到 G0-R015 |
| G0-R010 | G0-M2 | 表示几何诊断 | Single-X / Single-G / Emb-KNN | Actor splits 0-2 | cosine gap、final kNN purity | MUST | DONE | Actor best acc `single_x` 0.272；best kNN purity `single_g` 0.236；`emb_knn` self-confirmation 0.962 |
| G0-R011 | G0-M2 | 表示几何诊断 | ACR soft_topk_far005 | Actor splits 0-2 | cross-class pull、accuracy | MUST | DONE | acc 0.265，kNN purity 0.233，self-confirmation 0.069；低自确认未提升 |
| G0-R012 | G0-M2 | 表示几何诊断 | ACR soft_gate_far005 | Actor splits 0-2 | cross-class pull、accuracy | MUST | DONE | acc 0.264，kNN purity 0.230，self-confirmation 0.070；边纯度略高但表示不升 |
| G0-R013 | G0-M2 | 表示几何诊断 | Single-X / Single-G / Emb-KNN | Chameleon splits 0-2 | cosine gap、final kNN purity | MUST | DONE | Chameleon best acc `emb_knn` 0.317；best kNN purity `single_g` 0.544 |
| G0-R014 | G0-M2 | 表示几何诊断 | ACR soft_topk_far005 | Chameleon splits 0-2 | cross-class pull、accuracy | MUST | DONE | acc 0.287，kNN purity 0.537，self-confirmation 0.347；低于 control |
| G0-R015 | G0-M2 | 表示几何诊断 | ACR soft_gate_far005 | Chameleon splits 0-2 | cross-class pull、accuracy | MUST | DONE | acc 0.308，kNN purity 0.538；边更纯但仍低于 `emb_knn` acc |
| G0-R016 | G0-M3 | 解耦 smoke | Current both | Actor split0 | accuracy、loss、diagnostics | MUST | DONE | acc 0.263，final kNN purity 0.231，cosine gap 0.0060，semantic loss 8.481 |
| G0-R017 | G0-M3 | 解耦 smoke | Loss-only | Actor split0 | accuracy、cosine gap | MUST | DONE | acc 0.266，final kNN purity 0.234；与 Original-only 几乎持平 |
| G0-R018 | G0-M3 | 解耦 smoke | Graph-only | Actor split0 | accuracy、cosine gap | MUST | DONE | acc 0.259，final kNN purity 0.229；四组最差，提示 message passing 可能伤害表示 |
| G0-R019 | G0-M3 | 解耦 smoke | Original-only | Actor split0 | accuracy、cosine gap | MUST | DONE | acc 0.266，final kNN purity 0.234；四组最高 accuracy |
| G0-R020 | G0-M3 | 解耦完整 | Current / Loss-only / Graph-only / Original-only | Actor splits 0-2 | accuracy、macro-F1、gap | MUST | TODO | smoke 通过后运行 |
| G0-R021 | G0-M3 | 解耦完整 | Current / Loss-only / Graph-only / Original-only | Chameleon splits 0-2 | accuracy、macro-F1、gap | MUST | TODO | Gate 0 核心 |
| G0-R022 | G0-M3 | oracle 上界诊断 | Label-oracle semantic edges | Actor split0 | upper-bound accuracy | NICE | BLOCKED | 只作诊断，不能写方法 |
| G0-R023 | G0-M4 | `E_far` smoke | far off / mutual_x, lambda 0/0.02/0.05 | Actor split0 | far purity、accuracy | MUST | TODO | 先小网格 |
| G0-R024 | G0-M4 | `E_far` smoke | far off / mutual_x, lambda 0/0.02/0.05 | Chameleon split0 | far purity、accuracy | MUST | TODO | 先小网格 |
| G0-R025 | G0-M4 | `E_far` 完整 | 最有希望的 2-3 个 far 设置 | Actor splits 0-2 | accuracy、far cross-class rate | MUST | TODO | smoke 有信号再跑 |
| G0-R026 | G0-M4 | `E_far` 完整 | 最有希望的 2-3 个 far 设置 | Chameleon splits 0-2 | accuracy、far cross-class rate | MUST | TODO | smoke 有信号再跑 |
| G0-R027 | G0-M4 | soft gate 因果 | soft_topk vs soft_gate | Actor splits 0-2 | purity、coverage、accuracy | MUST | TODO | 不允许只看 accuracy |
| G0-R028 | G0-M4 | soft gate 因果 | soft_topk vs soft_gate | Chameleon splits 0-2 | purity、coverage、accuracy | MUST | TODO | 检查 Chameleon 是否真修复 |
| G0-R029 | G0-M5 | teacher proxy | fixed alpha 0.2/0.5/0.8/adaptive | Actor splits 0-2 | proxy-purity correlation | MUST | TODO | 判断 mode selector 基础 |
| G0-R030 | G0-M5 | teacher proxy | fixed alpha 0.2/0.5/0.8/adaptive | Chameleon splits 0-2 | proxy-purity correlation | MUST | TODO | 判断 mode selector 基础 |
| G0-R031 | G0-M5 | Gate 0 汇总 | analysis report | Actor/Chameleon | stop/go verdict | MUST | TODO | 决定是否 Gate 1 |
