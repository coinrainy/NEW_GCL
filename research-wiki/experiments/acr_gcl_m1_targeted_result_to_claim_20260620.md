---
type: experiment
node_id: exp:acr_gcl_m1_targeted_result_to_claim_20260620
title: "ACR-GCL M1 + targeted fixes result-to-claim"
date: 2026-06-20
idea_id: idea:acr_gcl_anti_confirmation_rewiring
status: analyzed
verdict: partial
route: narrow_claim
confidence: medium
external_reviewer: claude-opus-4-8
review_job_id: fc4f883003b94ff393797bbf58a2508f
review_thread_id: 398822c6-b4d2-4fc4-83e1-4d1e06d32010
integrity_status: provisional_no_experiment_audit
---

# ACR-GCL M1 + targeted fixes result-to-claim

## 结论

当前结果部分支持 ACR-GCL，但只支持窄机制 claim，不支持通用方法 claim。

## 支持的证据

- M1 中 ACR-GCL-min 的自确认率在 4/4 设置上明显低于 Emb-KNN：Actor 9.28% vs 96.15%，Chameleon 31.83% vs 90.23%，Cora-50% 27.77% vs 98.00%，Squirrel 17.50% vs 92.08%。
- Random-Same 明显弱于 ACR-GCL，说明不是单纯随机加边带来的收益。
- Squirrel 上有稳定阳性：M1 ACR 28.15，高于 Emb-KNN 27.03、Single-G 27.41、Single-X 23.47；targeted fix 2 可到 29.55。

## 不支持的证据

- B1 严格门槛未通过：只有 Squirrel 同时超过 Single-X、Single-G、Emb-KNN。
- Actor 和 Cora-50% 输给 Single-X；Chameleon 的 M1 主结果输给三个主要对照。
- targeted best 使用不同配置，不能当作统一方法主结果。
- `E_far` 与 soft gate 的边际贡献混合，尚不能写成核心贡献。
- 没有噪声边 setting，也没有完整 10 splits、强基线和 `EXPERIMENT_AUDIT.json`。

## 后续 gate

1. 先做 Actor/Chameleon 的因果链验证：低自确认率为什么没有转化为分类收益。
2. 冻结单一配置，跑 10 splits、多 seed 和显著性检验。
3. 做正式组件消融。
4. 补强基线、噪声边 setting 和 experiment audit。

