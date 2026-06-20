# Research Findings

## 2026-06-21 — Future Gate Miss Handling Policy

后续所有方法型路线的 Gate 未通过时，不再默认“一票否决”。Gate miss 应先做有边界的失败分型：区分 implementation/training instability、控制组不公平或不匹配、单个方法设计选择错误、核心机制缺失、以及需要 dataset-specific tuning 的不可推广问题。

如果存在清晰可修复信号，允许最多 2 次最小 rescue iteration。每次 rescue 必须写明一个 hypothesis、一个最小改动、一个预期结果，并用同一 Gate comparison set 复测。不得在 rescue 阶段扩展成强 baseline 矩阵、大规模超参搜索、诊断论文或负结果论文计划。

如果 rescue 后仍无法超过强 direct controls / full attention / matched controls，核心消融仍不成立，收益只支持 proxy、efficiency 或 dataset-specific tuning，则停止或 pivot。旧条目中的“立即停止”是当时路线的历史判定；未来执行以本节为准。

## 2026-06-20 — ACR-GCL result-to-claim 判定

外部评审使用 Claude MCP `claude-opus-4-8`，jobId `fc4f883003b94ff393797bbf58a2508f`。结论是 `claim_supported = partial`，路线为 `narrow_claim`，置信度 `medium`。

已支持的是机制性 claim：ACR-GCL 能显著降低 Emb-KNN 式语义重连自确认率，M1 中 4/4 设置都从约 90-98% 降到约 9-32%，且 Random-Same 结果说明收益不能简单归因于随机加边。

不支持的是通用方法 claim：B1 严格看只有 Squirrel 通过；Actor 输给 Single-X，Chameleon 的 M1 主结果输给所有主要对照，Cora-50% 输给 Single-X。`soft_gate` 和 `E_far` 的 targeted 结果是混合的，不能作为已验证核心贡献。

行动边界：不要直接进入全量 M2/M3 或论文主表。下一步应先做 Gate 0，验证“低自确认率能否转化为 Actor/Chameleon 上的分类收益”；若失败，应 pivot，不再作为通用方法论文推进。

## 2026-06-20 — ACR-GCL Gate 0 result-to-claim 判定

次级 Codex agent `019ee4a8-c49b-7293-b718-71dd9470d63c` 完成评审，trace 保存在 `.aris/traces/result-to-claim/2026-06-20_run02/`。结论是 `claim_supported = no`（针对方法提升主张），`route = narrow_to_diagnostic_negative`，`paper_go_decision = hold`，置信度 `medium`。由于没有 `EXPERIMENT_AUDIT.json`，该结论标注为 provisional。

Gate 0 结果继续支持窄机制 claim：ACR-GCL 能显著降低 Emb-KNN 式 semantic rewiring self-confirmation，并且 Chameleon 上存在真实的离线 semantic edge purity 增益。

但 Gate 0 不支持继续作为“方法提升论文”推进。Actor 上低 self-confirmation 没有带来更好 accuracy、final kNN purity 或 cosine gap；Chameleon 上即使离线边质量提升，训练后的 accuracy 仍低于 Emb-KNN，final kNN purity 低于 Single-G。Actor split0 解耦 smoke 显示 semantic loss 单独几乎等于 Original-only，semantic graph message passing 反而疑似有害。

行动边界：停止按 broad method claim 扩展主实验。若继续，应收窄为诊断/负结果方向，最小补充 Chameleon/Squirrel 的 loss/message-passing 解耦、Squirrel 几何诊断和 experiment audit。

## 2026-06-20 — 项目目标硬约束更新

用户明确项目目标必须是“方法改进 + 实验结果更好 + 发新方法论文”。因此，后续默认不再推进诊断论文、负结果论文或只解释失败的路线。

如果某条方法路线只能支持 diagnostic / negative / narrow mechanism claim，或者机制成立但 accuracy、representation、主指标不能稳定超过强 baseline，应直接停止该路线或 pivot 到新 idea，不应继续设计诊断补充实验来保留该路线。

对 ACR-GCL 的执行结论：当前 Gate 0 已经不支持方法提升论文，因此停止 ACR-GCL 路线；不执行此前 G1 诊断/负结果最小补充计划。下一步应重新进行方法型 idea discovery。

## 2026-06-20 — Reviewer backend 硬约束更新

用户明确要求后续 reviewer 改为 Codex 子智能体，而不是 Claude MCP。

执行边界：后续 `research-review`、`result-to-claim`、`experiment-audit`、代码审查和 go/no-go 评审，默认使用 Codex sub-agent / secondary Codex agent。除非用户明确要求使用 Claude MCP，否则不再默认调用 Claude MCP。

记录要求：trace 和报告中必须写真实 reviewer 来源。如果使用 Codex 子智能体，应记录 `multi_agent_v1.spawn_agent`、agent id 和 reasoning effort；不能误标为 Claude MCP。历史中已经发生的 Claude MCP 审查保留为历史事实。

## 2026-06-20 — 新方法型 idea discovery：GSC-GCL

按用户硬约束重新进行图对比学习节点分类方法型 idea discovery，默认 reviewer 使用 Codex 子智能体 `019ee4c1-2c8d-7650-bddd-cbfc4aa2aabc`，`model=gpt-5.5`，`reasoning_effort=xhigh`，未调用 Claude MCP。Trace 保存在 `.aris/traces/idea-discovery/2026-06-20_run01/`。

主推荐路线是 `GSC-GCL: Graph Similarity-Calibrated GCL`。该路线不改图、不做语义重连、不换 backbone，而是在现有 GRACE/GCA/EDA 类 base 上校准 contrastive denominator：为每个 anchor 构造可靠 negative set，排除 raw-feature kNN、近邻传播高相似和 EMA 不确定节点，并加入 negative similarity variance regularizer、within-view negatives 和 anchor-wise temperature。

继续边界：只允许进入 Gate 0 accuracy pilot。若只改善 negative variance、alignment、uniformity、kNN purity 等机制指标，但 frozen embedding + logistic regression accuracy 未达到预设阈值，应立即停止该路线，不转写诊断/负结果论文。Backup 路线为 `GateMix-GCL`，仅在 GSC-GCL Gate 0 失败后考虑。

## 2026-06-20 — GSC-GCL Gate 0 失败后 pivot 到 GateMix-GCL

GSC-GCL Gate 0 已失败：Actor -0.066pp、Chameleon +0.000pp、CiteSeer +0.189pp、Cora +0.031pp、Squirrel -0.096pp，没有达到 accuracy-first gate。因此停止 GSC-GCL，不继续 negative calibration、temperature、false-negative mask 或机制解释补充。

新的主候选是 `GateMix-GCL: Feature-Graph Reliability Gated Graph Contrastive Learning`。次级 Codex agent `019ee50f-e6fc-7920-a28c-4a7d3dba0482` 给出 verdict: `PROCEED WITH CAUTION`，trace 保存在 `.aris/traces/idea-discovery/2026-06-20_run02/`。

GateMix 的窄主张是：不修图、不校准 negatives，只用 label-free node-wise reliability gate 决定每个节点是否让 graph view 参与最终表示和 contrastive loss。下一步只允许 Gate 0 accuracy pilot：Cora、CiteSeer、Actor、Chameleon、Squirrel，比较 `base_grace`、`feature_only`、`graph_only`、`concat`、`global_mix`、`gatemix`。若平均提升 < +0.5pp、异配 3 数据少于 2 个提升，或 concat/global_mix 与 GateMix 持平，则停止 GateMix 并换题。

## 2026-06-20 — GateMix-GCL Gate 0 失败后 pivot 到 RawSafe TRAIL-SSL

GateMix-GCL Gate 0 已失败：90 个训练 run 完成后，`gatemix` 相对 `base_grace` 的 mean delta 为 -2.138pp；Cora -5.120pp、CiteSeer -16.038pp，虽在 Actor/Chameleon/Squirrel 有局部提升，但 macro mean 仍输给 `concat` 与 `global_mix`。因此停止 GateMix，不运行全量主实验、强 baseline 矩阵、诊断或负结果补充。

新的正向方法候选是 `RawSafe TRAIL-SSL: raw-safe diffusion trajectory response autoencoding`。Codex 子智能体 `019ee54a-95a4-76f3-9f96-4138a1d8c0aa` 负责候选生成/排序，Codex 子智能体 `019ee557-e7b1-7ef2-8221-e3dc8d95cb6b` 负责 novelty 与 go/no-go 评审，trace 保存在 `.aris/traces/idea-discovery/2026-06-20_run03/`，未调用 Claude MCP。

核心假设：direct multi-hop diffusion trajectory 特征很强但脆弱，尤其 Actor 上 raw feature 更可靠；RawSafe TRAIL 通过独立 raw branch 和低维 trajectory branch 学习互补的 diffusion response code，必须在 frozen embedding + logistic regression `test_acc` 上超过 direct no-training trajectory/SIGN/PROP controls。

执行边界：本路线 novelty score 仅 4/10，结论为 `PROCEED_WITH_CAUTION`。只允许进入便宜 Gate0 M0/M1；若不能比 `trail_x0_4`、`trail_plus_diff`、`raw_plus_trail_diff`、`raw_mae`、`graphmae_lite` 和 PROPGCL/PROP-style control 有明确 accuracy 增益，或 Actor raw collapse 持续，应立即停止，不转为诊断/负结果论文。

## 2026-06-20 — RawSafe TRAIL-SSL Gate 0 失败

RawSafe TRAIL-SSL M0/M1 pilot 已完成。实现文件为 `experiments/rawsafe_trail/rawsafe_trail_pilot.py` 和 `experiments/rawsafe_trail/run_gate0_m0_m1.py`；代码审查使用 Codex 子智能体 `019ee570-cd32-7881-88b7-a25c95e73f95`，最终 verdict 为 `APPROVE`，未调用 Claude MCP。

正式 M1 覆盖 Cora、CiteSeer、Actor、Chameleon、Squirrel，每个 3 seeds/splits，共 150 个 train/eval 单元，主判据为 frozen embedding + logistic regression `test_acc`。结果目录为 `experiments/rawsafe_trail/results/gate0_20260620_144503/`。

Gate0 verdict: **FAIL**。RawSafe 相对 per-dataset best direct control 的 macro mean delta 为 **-22.622pp**，只有 **1/5** 数据集在 direct best 的 -0.3pp 以内；Actor raw-safe 条件也失败，RawSafe 比 `max(raw_x, h_raw_only)` 低 **1.272pp**。分数据集看，RawSafe 在 Cora -37.408pp、CiteSeer -32.138pp、Chameleon -22.222pp、Squirrel -21.582pp，只有 Actor 相对 direct best +0.241pp，但仍低于 `h_raw_only`。

执行结论：停止 RawSafe TRAIL-SSL。不运行 M1-Abl、全量主实验、强 baseline 矩阵、诊断补充或负结果论文补充。下一步应回到新的图节点分类正向方法 idea discovery。

## 2026-06-20 — RawSafe 后的新正向方法候选：ELPA-GSSL

按用户要求，RawSafe TRAIL-SSL Gate0-FAIL 后已停止该路线，并切换到新的图节点分类正向方法 idea discovery。新推荐候选为 `ELPA-GSSL: Episodic Linear-Probe Alignment for Graph Self-Supervised Learning`。

核心路线：不再修补 augmentation、negative、feature/graph gate 或 diffusion trajectory，而是把最终 frozen logistic-regression evaluation interface 放进自监督训练目标。ELPA 从无标签图构造固定 pseudo node-classification episodes，在 support embedding 上解 closed-form ridge probe，并将 pseudo-query loss 通过 ridge solution 反传到 encoder。训练后丢弃 episode/probe，只保留 frozen embedding 给 logistic regression。

Codex 子智能体 `019ee59e-fab5-74e2-a7ff-51053c1f6872` 生成 TaskForge/ELPA 候选，Codex 子智能体 `019ee5a7-344c-7a90-8a7c-5f63b32ac04e` 完成 novelty/go-no-go review，Codex 子智能体 `019ee5ac-7554-7790-8712-311f193c8e8e` 完成 method review。未调用 Claude MCP。Trace 保存在 `.aris/traces/idea-discovery/2026-06-20_run04/`。

Reviewer 结论：ELPA novelty score 约 6/10，method review overall score 7.1/10，verdict 为 `REVISE`，但建议进入 **Gate0-only** experiment plan。最大风险是被读成 NaQ 无标签 episode generation、R2D2/MetaOptNet differentiable solver 和 PARETOGNN/AutoSSL multi-pretext bank 的拼接。因此 ELPA 必须只 claim `through-probe query loss for graph SSL`，episode bank 只是数据构造。

执行边界：只允许进入 ELPA Gate0 M0/M1。主判据仍是 frozen embedding + logistic regression `test_acc`。必须比较 `pseudo_ce_bank`、`ridge_no_grad`、`naq_style_proto`、`random_episode_labels`、`grace_lite`、`bgrl_lite`、`graphmae_lite` 等 controls。若 M1 不能超过强 SSL control，或与 `pseudo_ce_bank` / `ridge_no_grad` / `naq_style_proto` 持平，则立即停止 ELPA，不运行全量主实验、强 baseline 矩阵、role episode 扩展、诊断或负结果补充。

## 2026-06-21 — ELPA/LCD 后的新正向方法候选：ProbeSketch-SSL

按新的 idea-discovery 流程，ELPA 不再作为当前主路线推进。原因是它的 novelty 风险较高，容易被读成 NaQ 无标签 episode generation、TLP linear probing、R2D2/MetaOptNet differentiable solver 和 PARETOGNN/AutoSSL 多任务 pretext 的组合。

本轮 Codex 子智能体 `019ee5d8-888e-7390-b0ac-48ff23f6d27e` 先生成 COMPASS/LCD compatibility distillation 作为候选；Codex 子智能体 `019ee5dd-ee75-7590-8899-7a87dbd13d69` 随后做 novelty/go-no-go review，要求先跑 no-training sanity 对比 `compat_feature_lr` 与 `basis_concat_lr`。未调用 Claude MCP。

Sanity 结果已经淘汰 COMPASS/LCD：在 Cora、CiteSeer、Actor、Chameleon、Squirrel split0 上，`compat_feature_lr` 全部输给 `basis_concat_lr`，均值 **0.404 vs 0.605**。因此 compatibility route 停止，不进入训练实验。

新的主候选是 `ProbeSketch-SSL: Linear-Probe-Preserving Sketching for Graph Self-Supervised Learning`，由 Codex 子智能体 `019ee5e4-d742-7eb0-958e-83809c1e2cef` 在 pivot review 中推荐。核心想法是把强但不 paperable 的高维 `basis_concat_lr = [X, AX, A^2X, PPRX, X-AX, degree]` 作为 label-free teacher，训练一个维度不超过 512 的 compact SSL embedding，保留对线性探针有用的几何。

执行边界：ProbeSketch 只允许进入 Gate0 M0/M1。必须比较 `basis_concat_lr`、`basis_pca_512_lr`、`basis_random_proj_256_lr`、`basis_autoencoder_256_lr`、`raw_x_lr` 和轻量 SSL controls。只有当 `probesketch_full` 宏平均超过 `basis_concat_lr` >= +1.0pp、超过 `basis_pca_512_lr` >= +0.7pp，且 Actor 不低于 `raw_x_lr` 超过 0.3pp 时，才允许继续。若 PCA/autoencoder/random projection 能解释收益，或只能赢 raw feature 而不能赢 basis teacher，立即停止并 pivot。

## 2026-06-21 — ProbeSketch-SSL Gate 0 失败

ProbeSketch-SSL Gate0 已完成到足以判定的阶段。实现文件为 `experiments/probesketch_ssl/probesketch_ssl_pilot.py` 和 `experiments/probesketch_ssl/run_gate0_m0_m1.py`；代码审查使用 Codex 子智能体 `019ee601-d6fe-7122-a97c-1616b2e3f3ed`，未调用 Claude MCP。子智能体最后指出的 `to_markdown/tabulate` 报告依赖阻塞已改成本地 markdown fallback，并通过 `py_compile` 与 M0/M1 结果 JSON 解析检查。

M0 通过：`basis_concat_lr` 宏平均 0.6058，高于 `basis_pca_512_lr` 0.4857 和 `basis_autoencoder_256_lr` 0.5421，说明高维 basis teacher 确实是一个强 killer baseline，值得做严格 M1 pilot。

M1 在完成 Cora 三个 split 的全部变体后提前停止，因为已经触发硬失败：`probesketch_full` 平均 test acc 0.6381，低于 `basis_concat_lr` 0.8196（-18.158pp）、`basis_autoencoder_256_lr` 0.7588（-12.069pp）和最强 SSL control `grace_lite` 0.8037（-16.559pp）。同维消融也不支持 full objective：`probesketch_rank_only` 比 full 高 +8.764pp。

执行结论：停止 ProbeSketch-SSL。不运行完整 M1、强 baseline 矩阵、诊断补充或负结果论文补充。下一步应回到新的图节点分类正向方法 idea discovery。

## 2026-06-21 — CV-to-GNN 新方法候选：BPMC strict Gate0-only

按用户临时指令，本轮 idea-discovery 启用 CV-to-GNN 方法迁移模式，重点参考 Mixup/CutMix、MAE、DINO、token pruning/merging、FPN、AugMix/RandAugment、TTA、class-balanced learning 等计算机视觉方法，并迁移到图节点分类。

本轮使用 Codex 子智能体 `019ee627-448d-74a3-9de9-c3bd9a3a3950` 做发散式 idea generation，使用 Codex 子智能体 `019ee62b-b73a-7e00-ba7a-dca95ceaeac7` 做 novelty/go-no-go review，reasoning effort 均为 `xhigh`，未调用 Claude MCP。Trace 保存在 `.aris/traces/idea-discovery/2026-06-21_run02/`。

结论：没有发现稳 go 的方法路线。唯一值得进入严格 Gate0 的候选是 `BPMC: Boundary-Preserving Message Coarsening for Node Classification`。该路线从 ViT token merging/pruning 得到启发，但必须避免“直接把 token merge 搬到图上”的弱叙事，收窄为 boundary-preserving local message budget：压缩冗余同配消息为 consensus prototypes，同时保留高差异 boundary messages。

Reviewer 判定 BPMC novelty 约 5/10，positive-method potential 约 6/10，verdict 为 `Weak Go / strict Gate0-only`。主要撞车边界包括 NAGphormer、Tokenphormer、SwapGT、Redundancy-Free Message Passing、GAT/heterophily-aware aggregation、SIGN/GAMLP/MixHop 和 DropMessage。

执行边界：只允许 cheap Gate0。必须比较 `raw_x_lr`、`basis_concat_lr`、`best_single_basis_block_lr`、GCN/GAT/GraphSAGE、full-attention ego control、random merge、no-boundary、BGRL/GraphMAE-lite（如走 SSL 评估）以及可行的 tokenized graph Transformer control。若不能在 macro mean 上超过强 direct controls，或 boundary preservation 消融不成立，不应立刻否定整条路线；先做 Gate miss triage，判断是否是实现、训练、控制组设置或单个方法设计选择导致。如果存在清晰可修复信号，允许最多 2 次最小 rescue；若 rescue 后仍不能形成 accuracy-first 改进，则停止或 pivot，不扩展为强基线矩阵、诊断补充或负结果论文。

## 2026-06-21 — BPMC M0 Gate 失败，已完成 bounded rescue

按 `/experiment-bridge` 实现了 BPMC Gate0 pilot，代码位于 `experiments/bpmc_message_coarsening/bpmc_gate0.py` 和 `experiments/bpmc_message_coarsening/run_gate0_m0_m1.py`。代码审查使用 Codex 子智能体 `019ee645-64c8-7883-ade0-350d103da144`，未调用 Claude MCP。

审查先发现重复选择 consensus/boundary edge、PubMed 路径、M1 smoke 误报正式 PASS、M0 miss 自动进入 M1、resume 复用旧结果等 blocking issue。已修复：full selection disjoint，PubMed data sanity 通过，结果记录 code hash，M0 miss 不再 auto-M1，正式 Gate0-PASS 需要 PubMed + 至少 3 seeds，rescue 记录预声明 expected outcome。

最终 M0 在 Cora split0 上仍失败。修复后的 M0 v3：`bpmc_full_k4=0.8058`，低于 `gcn=0.8418` 和 `bpmc_no_boundary_k4=0.8238`，也低于 `bpmc_random_merge_k4=0.8118`。Rescue 1 使用 degree-hybrid selector，`bpmc_full_k4=0.8090`，仍低于 no-boundary/random。Rescue 2 使用 residual selector，`bpmc_full_k4=0.8100`，仍低于 no-boundary/random，且低于 best GCN/GAT 超过 3pp。

结论：这不是一次失败后立即否定；已经完成实现修复和两次最小 rescue。由于 boundary preservation 消融始终不成立，BPMC 当前路线停止在 M0，不启动 M1、3-split expansion 或 result-to-claim。下一步应 pivot 到新的节点分类正向方法 idea。
