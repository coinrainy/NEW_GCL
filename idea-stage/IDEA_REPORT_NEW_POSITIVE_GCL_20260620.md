# 新一轮正向方法型 GCL 节点分类 idea report

**日期**: 2026-06-20  
**目标**: 方法改进 + frozen embedding + logistic regression `test_acc` 更好 + 可发展为正向方法论文  
**硬约束**: 不继续 ACR-GCL semantic rewiring、GSC-GCL negative calibration、GateMix reliability gate、RawSafe diffusion trajectory / masked trajectory reconstruction。机制指标只能辅助解释，不能替代 `test_acc`。  
**Reviewer route**: 本轮为主 agent 生成与本地/网页文献核对；未调用 Claude MCP。后续 go/no-go、result-to-claim、代码审查应按项目约束使用 Codex 子智能体并记录真实 trace。

## Landscape 摘要

当前 node-level GCL 的拥挤区很明确：PolyGCL/HLCL/AS-GCL/S3GCL 等覆盖低高频和 spectral filter；GCL-JAM 覆盖 attribute-topology joint spectral augmentation；M3P-GCL 和 H^3GNNs/HarmonyGNNs 覆盖 homophily/heterophily 的联合消息传递或结构编码；GRASS 覆盖 augmentation-free node-attribute self-contrast；UGCL/NML-GCL 覆盖 uncertainty、hard negative、false negative；EDA-GCL/AMD-GCL 覆盖 edge self-adversarial / discrepancy augmentation；GraphMAE/DGMAE/Cur-MGAE 覆盖 masked reconstruction、discrepancy-aware 和 curriculum masked autoencoding。

因此新 idea 不应再是“更好的随机增强”“更聪明的 edge add/drop”“negative mask/temperature”“node-wise reliability gate”“直接 low/high spectral fusion”“masked raw feature reconstruction”“多阶 diffusion trajectory 压缩”。本轮推荐把预训练目标转向更贴近最终评估的 surrogate：**让 encoder 在无标签 synthetic/pseudo node-classification episodes 上学会产生适合 frozen linear probe 的表示**。这仍是正向方法目标，Gate0 直接以 real-label frozen LR `test_acc` 判定。

## Ranked table

| Rank | Idea | 核心切口 | 实现成本 | Novelty 风险 | Gate0 预期 | Verdict |
|---:|---|---|---|---|---|---|
| 1 | **TaskForge-SSL** | 合成无标签 node-classification tasks，直接优化 episodic linear-probe readiness | 中 | 中 | 最可能在 homophily + heterophily 混合 benchmark 上给 broad signal | **Top 1** |
| 2 | **EpiLP-SSL** | 局部标签传播行为的自监督 surrogate | 中低 | 中 | 若真实标签可由 feature/graph seed propagation 近似，会很快出信号 | **Backup 1** |
| 3 | **RoCo-SSL** | structural role 与 semantic content 解耦，但最终固定 concat 给 LR | 中 | 中 | Actor/WebKB 类异配图潜力较高 | **Backup 2** |
| 4 | RankProp-SSL | 只学习候选节点相对 order/rank，不做 hard negatives | 低 | 中 | 便宜、稳定，但可能提升有限 | Worth pilot |
| 5 | ScaleLadder-SSL | ego -> neighborhood -> community 的跨尺度 curriculum | 中 | 中高 | 可补足跨尺度信息，但要防止像 M3P/Cur-MGAE | Worth pilot |
| 6 | FisherProto-SSL | balanced OT prototypes + Fisher separability surrogate | 中 | 中高 | 若类簇明显，Cora/CiteSeer/Amazon 可能强 | Risky |
| 7 | BoundaryBand-SSL | pseudo-boundary margin shaping，直接改善 linear separability | 中 | 高 | 可能提升边界数据，但 pseudo-boundary 噪声大 | Risky |
| 8 | RelWalk-SSL | 无监督 latent relation-walk grammar，服务异配结构 | 中高 | 中高 | WebKB/Actor 可能有局部信号 | Risky |
| 9 | SignTask-SSL | 合成 homophilic/heterophilic signed pseudo tasks | 中 | 高 | 若 synthetic task family 命中真实标签生成机制可强 | High-risk positive |
| 10 | ComRes-SSL | community prototype + node residual 表示学习 | 低中 | 中高 | 可能是 IGCL/GRASS 附近的小创新 | Lower priority |

## 1. TaskForge-SSL: synthetic node-classification task pretraining

**具体做什么 / 训练什么 / 跑什么**

1. 生成一组无标签 synthetic node-classification episodes：feature-kmeans labels、raw-feature kNN cluster labels、LP-smoothed pseudo labels、high-frequency / graph-coloring pseudo labels、degree/WL/egonet role labels。
2. 每个 episode 模拟真实 low-label split：抽少量 pseudo train nodes，留 pseudo query nodes；在当前 embedding 上用 closed-form ridge / differentiable linear probe 拟合 pseudo train，再用 query CE / MSE 反传到 encoder。
3. encoder 用普通 PyG GCN/MLP/GPR-style backbone 即可；训练时混合 variance/covariance 防坍塌，最终只输出 frozen embedding，真实标签只用于最后 logistic regression。
4. M0 先不做复杂 differentiable probe：用 pseudo-task CE + fixed ridge probe smoke；M1 再实现 episodic ridge objective。

**Hypothesis**: 真实 node classification label 往往是 content cluster、local propagation、heterophily sign、structural role 的混合；如果自监督阶段直接训练“适合线性探针解这些任务”的 embedding，会比 view contrast / reconstruction 更贴近最终 frozen LR 指标。

**Overlap / 差异**

- PolyGCL/GCL-JAM: 不做 spectral filter 或 attribute-topology spectral augmentation；synthetic task family 可以包含高低频伪任务，但贡献是 evaluation-aligned episodic objective。
- M3P-GCL/H^3GNNs: 都关心 homophily/heterophily，但 TaskForge 不设计新消息传递范式，重点是无标签任务分布 + linear-probe surrogate。
- GRASS: 都减少显式 augmentation 依赖；GRASS 是 self-contrast，TaskForge 是 synthetic supervised episodes。
- UGCL/EDA-GCL: 不做 uncertainty-guided augmentation、不做 edge adversarial。
- GraphMAE/DGMAE/RawSafe: 不重构 raw feature、edge discrepancy 或 diffusion trajectory。

**Gate0 M0/M1**

- M0: Cora/CiteSeer/Actor/Chameleon/Squirrel，3 seeds/splits。只跑 pseudo-task bank + non-differentiable fixed encoder smoke，确认 synthetic tasks 不崩、pseudo class balance 合理。
- M1 controls: `raw_x`, `base_grace`, `bgrl_lite`, `graphmae_lite`, `cluster_ce_only`, `lp_episode_only`, `role_episode_only`, `taskforge_no_probe`, `taskforge_full`。
- PASS: `taskforge_full` macro mean 比最强 SSL control 高 >= +1.0pp；至少 4/5 数据不低于 per-dataset best control -0.3pp；异配三图中至少 2 个提升；同质图 Cora/CiteSeer 不能大跌。
- FAIL: 只提升 synthetic-task accuracy 但 real-label LR 无提升；macro <= best control +0.3pp；或收益完全来自 `cluster_ce_only`，说明核心 episodic probe 没贡献。

## 2. EpiLP-SSL: episodic label-propagation surrogate

**具体做什么 / 训练什么 / 跑什么**

1. 从 feature clusters / role clusters 中抽 pseudo seed sets，在原图、feature-kNN 图、PPR 图上分别做 label propagation，得到多个 soft pseudo posterior `q_i`。
2. 训练 encoder 让节点 embedding 到 pseudo seed prototypes 的线性 probe 预测 `q_i`，同时约束同一节点在不同 LP graph 上的 high-confidence posterior order 一致。
3. 最终 embedding 使用 `[h, prototype-logit-statistics]` 或仅 `h` 做 frozen LR；不使用真实标签、不改边、不做 negative calibration。

**Hypothesis**: 低标签节点分类的实际归纳偏置很接近“少量种子 + 局部传播 + 线性分类器”；直接预训练这种行为，比 instance contrast 更贴近 downstream。

**Overlap / 差异**

- 与 label propagation / self-training 接近，但训练阶段不使用真实标签，且目标是 embedding 的 LR-readiness。
- 比 TaskForge 窄，只覆盖 LP-like pseudo tasks；比 PolyGCL/GCL-JAM/M3P/GRASS/UGCL/EDA/GraphMAE 更像任务 surrogate 而非 view/reconstruction。
- 与 RawSafe 无关，不压缩 diffusion trajectory；LP posterior 是 pseudo supervision，不是重构多阶响应。

**Gate0 M0/M1**

- M0: no-training LP posterior features + LR，比较 `raw_x`, `feature_kmeans_logits`, `lp_logits_original`, `lp_logits_knn`, `lp_logits_ppr`。
- M1 controls: `base_encoder`, `lp_ce_only`, `lp_order_only`, `lp_original_only`, `lp_knn_only`, `epilp_full`, `shuffled_lp_targets`。
- PASS: full 相对最强 no-training LP/logit control 和 `graphmae_lite` macro >= +0.8pp；Actor 不低于 raw_x -0.3pp；Chameleon/Squirrel 至少一个 >= +1pp。
- FAIL: 只在 homophilic 图有效、异配三图全掉；或 shuffled target 差距很小，说明模型只靠正则/容量。

## 3. RoCo-SSL: role-content disentangled representation

**具体做什么 / 训练什么 / 跑什么**

1. 预计算 role descriptors：degree bins、egonet density、2-hop degree profile、WL colors、motif/triangle proxy、Laplacian PE sign-invariant stats；content descriptors 来自 raw X / feature clusters。
2. 用两个轻量 branch 学 `h_content` 与 `h_role`：content branch 做 feature/prototype prediction，role branch 做 role descriptor rank/class prediction。
3. 加 orthogonality / cross-covariance penalty 防止两个 branch 复制；最终固定 concat `[h_content, h_role]` 给 LR，不做可学习 gate。

**Hypothesis**: 异配图中标签经常由文本/content 与结构角色共同决定；显式解耦后 concat，比单一路径 message passing 或 feature-only 更容易被 frozen LR 利用。

**Overlap / 差异**

- 与 H^3GNNs/M3P 都关心 homophily+heterophily，但 RoCo 不靠宏/微消息传递，也不做 spectral branch。
- 与 GRASS 接近 augmentation-free，但 GRASS 主打 node-attribute self-contrast；RoCo 明确学习 role/content 两类可线性组合的因子。
- 与 GraphMAE/DGMAE 不同：不是重构 masked feature/discrepancy，而是预测 role/content surrogate。
- 不是 GateMix：没有 node-wise reliability gate 或按节点选择分支。

**Gate0 M0/M1**

- M0: no-training `raw_x`, `role_desc`, `[raw_x, role_desc]`, WL/color one-hot features + LR。
- M1 controls: `content_only`, `role_only`, `concat_no_ortho`, `roco_full`, `random_role_desc`, `graphmae_lite`。
- PASS: heterophily macro (Actor/Chameleon/Squirrel) 比 best content-only/role-only >= +1.0pp，overall macro >= +0.7pp；Cora/CiteSeer 不比 content-only 低 >0.5pp。
- FAIL: concat_no_ortho 已等于 full，说明方法没有核心贡献；或 role_desc no-training 已是全部收益。

## 4. RankProp-SSL: propagation-order consistency without negatives

**具体做什么 / 训练什么 / 跑什么**

1. 对每个节点构造小候选池：1-hop、2-hop、feature-kNN、random far nodes；用 raw similarity、PPR influence、role similarity 产生若干 teacher rankings。
2. 训练 embedding 只满足 pairwise order：比起节点 `b`，节点 `a` 应更接近 anchor；使用 ListNet/hinge rank loss，不使用 InfoNCE denominator。
3. final embedding frozen LR；rank teachers 只在训练期用，避免 hard negative / false negative calibration 路线。

**Hypothesis**: 节点分类需要相对邻近关系和候选排序，而不是绝对重构或全 batch negative discrimination；order-only objective 对 false negative 更稳，并能保留异配图中多种相似性。

**Overlap / 差异**

- 与 GSC-GCL 的区别：不校准 negatives、不调 temperature、不构造 reliable negative set；所有候选只提供相对 order。
- 与 UGCL/NML-GCL 不同：不用 uncertainty 或 negative metric。
- 与 PolyGCL/GCL-JAM/M3P/EDA 无直接重叠；可被质疑为 metric learning，因此必须靠 Gate0 accuracy。

**Gate0 M0/M1**

- M0: 直接把 rank teacher scores 拼成 features，LR 看上限。
- M1 controls: `raw_similarity_rank`, `ppr_rank`, `role_rank`, `rankprop_full`, `rankprop_no_role`, `rankprop_random_order`, `base_grace`。
- PASS: full macro 比 best single-rank teacher 和 base_grace >= +0.8pp；random_order 明显失败；至少 4/5 数据不崩。
- FAIL: 只改善 retrieval/rank metric，LR test_acc 无提升；或和 single raw similarity rank 持平。

## 5. ScaleLadder-SSL: cross-scale curriculum consistency

**具体做什么 / 训练什么 / 跑什么**

1. 构造三层无标签 targets：ego raw/content prototype、local subgraph pooled prototype、Louvain/PPR community prototype。
2. 训练课程从 easy 到 hard：先节点-ego consistency，再节点-local consistency，最后节点-community order consistency；每阶段冻结前一阶段 teacher snapshot。
3. 最终 embedding concat 最后一层与一个浅层 residual，不做 node gate。

**Hypothesis**: 很多数据集的标签既不是纯 ego content，也不是纯 community；课程式跨尺度一致性能让 embedding 同时保留局部判别和中尺度上下文。

**Overlap / 差异**

- 与 M3P-GCL 都是多尺度，但 ScaleLadder 是 curriculum surrogate，不是 macro/micro message passing。
- 与 Cur-MGAE 都有 curriculum，但不做 masked edge/feature reconstruction。
- 与 GCL-JAM/PolyGCL 不走 spectral augmentation；与 RawSafe 不走 multi-hop trajectory compression。

**Gate0 M0/M1**

- Controls: `ego_only`, `local_only`, `community_only`, `all_scales_no_curriculum`, `scaleladder_full`, `reversed_curriculum`, `graphmae_lite`, `bgrl_lite`。
- PASS: full 比 no_curriculum >= +0.5pp，overall 比 best SSL control >= +0.8pp；异配至少 2/3 不低于 best single-scale。
- FAIL: reversed/no_curriculum 持平，说明 curriculum 非核心；或 community 阶段导致 Actor/Chameleon 大跌。

## 6. FisherProto-SSL: balanced OT prototype Fisher surrogate

**具体做什么 / 训练什么 / 跑什么**

1. 在 raw/content/role feature 上做 balanced Sinkhorn k-means，得到多个 prototype assignments，避免大类吞噬。
2. 训练 encoder 最大化 pseudo-class between-prototype distance、最小化 within-prototype scatter，同时对不同 prototype systems 做 consistency。
3. 最终 frozen embedding；不使用真实标签，不做 contrastive negatives。

**Hypothesis**: frozen logistic regression 需要类间 margin 和类内 compactness；balanced OT prototypes 能比普通 clustering 更稳定地提供类形 surrogate。

**Overlap / 差异**

- 接近 DeepCluster / DSSL / prototype SSL，而不是 GCL augmentation。
- 与 GCL-OT 可能有名义重叠，但这里 OT 只用于无标签 prototype task，不做 graph-text heterophily alignment。
- 与 GRASS/GraphMAE/UGCL/EDA/RawSafe 差异清楚。

**Gate0 M0/M1**

- Controls: `kmeans_ce`, `sinkhorn_ce`, `fisher_no_ot`, `fisherproto_full`, `random_balanced_proto`, `base_grace`。
- PASS: full 比 kmeans_ce 和 sinkhorn_ce >= +0.7pp；overall 比 base_grace/graphmae_lite >= +0.8pp。
- FAIL: 只在 Cora/CiteSeer 有效，异配三图平均掉 >1pp；或 random balanced prototype 不差。

## 7. BoundaryBand-SSL: pseudo-boundary margin shaping

**具体做什么 / 训练什么 / 跑什么**

1. 用多套 pseudo labels 识别 boundary-band nodes：LP posterior entropy 高、cluster assignment margin 小、role/content assignments 冲突。
2. 对非边界节点做 compact prototype loss；对边界节点做 margin-ranking loss，让它们远离错误 prototype 但不强行拉到单一簇。
3. 输出 frozen embedding，用 LR 评估边界处理是否转化为 accuracy。

**Hypothesis**: 很多失败来自边界节点被 contrast/reconstruction 拉错；显式训练边界 margin 能改善线性可分性，尤其 Chameleon/Squirrel。

**Overlap / 差异**

- 容易被质疑像 uncertainty，需强调不是 UGCL 式增强/损失权重，而是 pseudo decision-boundary representation shaping。
- 不做 EDA edge adversarial、不做 GSC negative mask、不做 GateMix routing。
- 与 GraphMAE/DGMAE 不同，不重构 discrepancy，只塑造 pseudo-boundary margin。

**Gate0 M0/M1**

- Controls: `proto_compact_only`, `boundary_entropy_only`, `boundaryband_full`, `boundary_random_nodes`, `ugcl_lite_if_available`, `base_grace`。
- PASS: Chameleon/Squirrel 至少一个 > +1pp，overall >= best control +0.7pp；random boundary 明显差。
- FAIL: 只提升 boundary proxy，不提升 LR；或需要真实验证集调 boundary threshold。

## 8. RelWalk-SSL: latent relation-walk grammar

**具体做什么 / 训练什么 / 跑什么**

1. 无监督给边/二跳关系分 latent relation type：content-similar、content-different-but-role-similar、role-only、weak/noisy。
2. 从每个节点采样短 walks，训练 encoder 预测 relation-type sequence / next relation，而非预测 next node。
3. final embedding concat node content embedding 与 relation-walk embedding。

**Hypothesis**: 异配图标签常来自“连接模式语法”而不是邻居同类；relation-walk grammar 能捕获 actor/page/web 结构角色，对 LR 有益。

**Overlap / 差异**

- 与 M3P/H^3GNNs 都触及 heterophily，但 RelWalk 不做低高频或宏微传播，而是预测 latent relation sequence。
- 与 EDA/EPAGCL 不同，不学习 edge augmentation。
- 与 role2vec/struc2vec 接近，必须证明 content+relation grammar 对节点分类强于 role descriptors 直接拼接。

**Gate0 M0/M1**

- Controls: `role_desc_lr`, `node2vec_walk`, `relwalk_no_content`, `relwalk_full`, `random_relation_types`, `roco_full`。
- PASS: Actor/WebKB 或 Actor/Chameleon/Squirrel heterophily macro 比 role_desc/node2vec >= +1pp；overall 不输 RoCo。
- FAIL: relation types 直接作为 features 已达到 full；或 random relation 持平。

## 9. SignTask-SSL: synthetic homophily/heterophily signed tasks

**具体做什么 / 训练什么 / 跑什么**

1. 生成两类 pseudo tasks：smooth labels (neighbor-consistent) 与 alternating/sign labels (neighbor-disagreeing)，再混入 content-cluster labels。
2. 训练 encoder 支持一个共享 linear probe 同时解这些 signed tasks，或用 small task token 指示 task family。
3. final embedding 去掉 task token，只做真实 LR。

**Hypothesis**: 如果真实 benchmark 混合 homophily 与 heterophily，预训练应覆盖“同邻同类”和“同邻异类”两种标签生成机制，而不是只假设 smoothness。

**Overlap / 差异**

- 与 H^3GNNs/HarmonyGNNs 最近，风险较高；差异是任务分布/linear-probe surrogate，而不是联合结构编码架构。
- 与 PolyGCL/HLCL 也都承认高频重要，但这里不做 spectral filter。
- 与 RawSafe 不用 diffusion trajectory。

**Gate0 M0/M1**

- Controls: `smooth_tasks_only`, `signed_tasks_only`, `content_tasks_only`, `signtask_full`, `task_labels_shuffled`, `taskforge_full`。
- PASS: full 比 smooth-only 在异配三图 >= +1pp，且不伤 Cora/CiteSeer；overall 与 TaskForge 接近。
- FAIL: signed tasks 让 homophilic 图大跌；或不如 TaskForge，说明单独路线不值得。

## 10. ComRes-SSL: community prototype plus node residual

**具体做什么 / 训练什么 / 跑什么**

1. 用 Louvain/PPR/feature-kNN communities 得到 community prototypes。
2. 训练 node embedding 分解为 community component + residual component：component 预测 community，residual 预测 node-specific content/role residual。
3. final embedding concat `[community_component, residual]`，用 LR 评估。

**Hypothesis**: 节点分类常需要 community prior，但错误 community 会吞掉个体差异；显式 residual 可以比 pure community contrast 更稳。

**Overlap / 差异**

- 与 IGCL-CS/community contrast 接近，novelty 风险高。
- 与 GRASS/GraphMAE/PolyGCL 差异尚可，但作为主线偏弱。
- 与 GateMix 不同，没有 reliability gate；与 RawSafe 无关。

**Gate0 M0/M1**

- Controls: `community_id_lr`, `community_proto_only`, `residual_only`, `comres_full`, `igcl_cs_lite_if_available`, `base_grace`。
- PASS: full 比 community_proto_only/residual_only >= +0.7pp，overall 比 base_grace >= +0.8pp。
- FAIL: 被 community_id_lr 或 IGCL-CS-lite 追平；或异配图社区噪声导致大跌。

## 推荐执行顺序

1. **Top 1: TaskForge-SSL**。它最符合“不是小补丁”的要求，并且把训练目标直接对齐 frozen LR 节点分类。M0/M1 可控，失败也能快速停止。
2. **Backup 1: EpiLP-SSL**。如果 TaskForge 太宽或实现 episodic probe 不稳定，就先做 LP surrogate 的窄版。
3. **Backup 2: RoCo-SSL**。如果前两条 pseudo-task/LP 受噪声影响，RoCo 是更工程稳定的 role-content 解耦路线，尤其适合 Actor/Chameleon/Squirrel。

## Gate0 总协议

- 数据集: Cora, CiteSeer, PubMed 可先 Cora/CiteSeer；Actor, Chameleon, Squirrel 必跑；若时间允许加 Texas/Wisconsin/Cornell。
- split: homophilic 用 random 10/10/80；heterophilic 用 Geom-GCN 48/32/20；每个 M1 至少 3 seeds/splits。
- 主指标: frozen embedding + logistic regression `test_acc`。
- 必备 controls: `raw_x`, `feature_only_mlp`, `base_grace`, `bgrl_lite`, `graphmae_lite`, 方法对应的 no-training surrogate features, 方法核心 ablation, shuffled/random target negative control。
- 通用 PASS: macro mean 比最强可比 control >= +0.8 至 +1.0pp；至少 4/5 数据不低于 per-dataset best control -0.3pp；异配三图至少 2 个正收益；没有依赖真实验证集反复调参。
- 通用 FAIL: 只赢机制 proxy；只赢弱 baseline；平均提升 < +0.3pp；Cora/CiteSeer 或 Actor 出现不可接受 collapse；核心 ablation 与 full 持平。

## Sources checked

- Local: `research-wiki/query_pack.md`, `literature/gcl-node-classification-review.md`, `findings.md`。
- Web anchors: PolyGCL ICLR 2024; GCL-JAM AAAI 2025; M3P-GCL AAAI 2025; UGCL IJCAI 2025; GRASS IJCAI 2025; EDA-GCL AAAI 2026; GraphMAE KDD 2022; DGMAE arXiv/KDD 2025; H^3GNNs arXiv 2025; Cur-MGAE ICML 2025.
