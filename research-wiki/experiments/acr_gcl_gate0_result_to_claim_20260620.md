---
type: experiment
node_id: exp:acr_gcl_gate0_result_to_claim_20260620
title: "ACR-GCL Gate 0 result-to-claim"
date: 2026-06-20
idea_id: idea:acr_gcl_anti_confirmation_rewiring
status: analyzed
verdict: no_for_method_claim
route: narrow_to_diagnostic_negative
confidence: medium
external_reviewer: secondary_codex_agent
review_agent_id: 019ee4a8-c49b-7293-b718-71dd9470d63c
review_trace: .aris/traces/result-to-claim/2026-06-20_run02/
integrity_status: provisional_no_experiment_audit
---

# ACR-GCL Gate 0 result-to-claim

## 结论

Gate 0 不支持继续把 ACR-GCL 作为“方法提升论文”推进。结果支持诊断性发现：ACR-GCL 可以降低 Emb-KNN 式 self-confirmation，并且在 Chameleon 上能提升离线 semantic edge purity；但这些信号没有转化为更好的 final kNN purity、cosine gap 或节点分类 accuracy。

## 支持的证据

- M1 中 ACR-GCL-min 在 4/4 设置上显著降低 self-confirmation：Actor 9.28% vs 96.15%，Chameleon 31.83% vs 90.23%，Cora-50% 27.77% vs 98.00%，Squirrel 17.50% vs 92.08%。
- Chameleon 离线边质量有真实提升：best ACR purity 0.586，高于 best control 0.536，且 avg semantic degree 10.34 vs 12.70，不只是靠大幅删边。
- proxy 指标有诊断价值：candidate_bin4_fraction vs purity Spearman 0.796，teacher_overlap vs purity 0.744。

## 不支持的证据

- Broad accuracy claim 不成立：严格只有 Squirrel 同时超过 Single-X、Single-G、Emb-KNN；Actor 输给 Single-X，Chameleon 输给 Emb-KNN/Single-G，Cora-50% 输给 Single-X。
- Actor 上低 self-confirmation 没有带来更好表示：ACR acc 0.264-0.265 低于 Single-X 0.272，final kNN purity 0.230-0.233 低于 Single-G 0.236。
- Chameleon 上离线边更纯没有转化为训练收益：ACR acc 0.287-0.308 低于 Emb-KNN 0.317，final kNN purity 0.537-0.538 低于 Single-G 0.544。
- Actor split0 解耦显示 semantic loss 单独几乎等于 Original-only，semantic graph message passing 疑似净伤害。

## 路线

停止按方法提升主张扩展主实验。若继续，应改成诊断/负结果方向：研究为什么降低 self-confirmation 和提升离线边纯度没有带来 GCL 下游性能提升。

## 最小后续验证

1. 在 Chameleon split0 与 Squirrel split0 复制 semantic loss/message passing 解耦。
2. 给 Squirrel 阳性结果补几何诊断，判断是否是真实机制或数据集 artifact。
3. 补 `EXPERIMENT_AUDIT.json`，把 provisional 完整性状态升级。
