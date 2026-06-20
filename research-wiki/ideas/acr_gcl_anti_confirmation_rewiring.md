---
type: idea
node_id: idea:acr_gcl_anti_confirmation_rewiring
title: "ACR-GCL: Anti-Confirmation Semantic Rewiring for Graph Contrastive Learning"
stage: gate0_evaluated
outcome: diagnostic_negative_hold
created: 2026-06-18
target_gaps:
  - GCL-GAP-001
  - GCL-GAP-002
  - GCL-GAP-003
  - GCL-GAP-006
---

# ACR-GCL：抗自确认语义重连图对比学习

## 状态

不再推荐作为新的方法提升型 idea 继续推进。Gate 0 后应按诊断/负结果方向 hold，或停止该方法路线。

2026-06-20 result-to-claim 更新：M1 与 targeted fix 结果只支持“降低语义重连自确认率”的窄机制 claim，不支持“通用提升节点分类”的方法 claim。继续推进前必须先通过 Gate 0：解释并验证低自确认率如何转化为 Actor/Chameleon 上的分类收益。

2026-06-20 Gate 0 result-to-claim 更新：Gate 0 没有通过。ACR-GCL 能降低 self-confirmation，并在 Chameleon 上提升离线 semantic edge purity，但这些信号没有转化为更好的 final kNN purity、cosine gap 或 accuracy。Actor split0 解耦显示 semantic loss 无明显正贡献，semantic graph message passing 疑似有害。因此不应继续作为 broad method paper 推进；若继续，只能收窄为诊断/负结果论文。

## 核心假设

语义重连可以提升图对比学习节点分类，但直接使用当前嵌入近邻会放大早期错误。使用异源双教师、时间稳定和遮蔽一致，可以降低错误语义边进入消息传递图的概率。

## 方法摘要

1. 特征教师学习属性语义。
2. 结构教师学习原图结构支撑。
3. 两教师共同决定语义边、远程正样本和可疑结构边。
4. 候选语义边必须时间稳定，才进入语义图。
5. 遮蔽属性或结构后仍稳定的边才保留高权重。
6. 原图视图和语义图视图共同训练。

## 必要验证

- 异配图和噪声边图平均提升。
- 自确认率低于 AFGRL / SUBLIME。
- 裸双教师版本必须优于单教师近邻图。
- 模块消融必须证明时间稳定和遮蔽一致不是堆叠。

## 当前 result-to-claim 边界

- 已支持：ACR-GCL-min 在 4/4 设置上显著降低 Emb-KNN 式自确认率。
- 未支持：B1 通用 accuracy 门槛。严格只有 Squirrel 同时超过 Single-X、Single-G、Emb-KNN。
- 未支持：`E_far` 与 soft gate 作为已验证核心贡献。
- 未覆盖：噪声边图、完整 10 splits、强基线、experiment audit。
- Gate 0 后决策：`narrow_to_diagnostic_negative`。不能按通用方法论文推进；只有在补充最小验证和 experiment audit 后，才可考虑诊断/负结果论文。

## 相关文件

- `idea-stage/IDEA_REPORT.md`
- `refine-logs/FINAL_PROPOSAL.md`
- `refine-logs/EXPERIMENT_PLAN.md`
- `refine-logs/RESULT_TO_CLAIM_20260620_173148.md`
- `.aris/traces/idea-discovery/2026-06-18_run01/004-acr-gcl-critique.response.md`
