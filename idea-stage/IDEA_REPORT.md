# CV-to-GNN 节点分类 Idea Discovery 报告

**方向**: 参考计算机视觉中的方法改造范式，迁移到图节点分类，寻找能稳定提升性能并支撑正向方法论文的新 idea。  
**日期**: 2026-06-21  
**Pipeline**: research-lit -> idea-creator -> novelty-check -> research-review -> research-refine-pipeline  
**Reviewer route**: Codex 子智能体；未调用 Claude MCP。  
**Trace**: `.aris/traces/idea-discovery/2026-06-21_run02/`

## Executive Summary

本轮没有发现“稳 go”的方法路线。唯一值得进入严格 Gate0 的候选是 **Boundary-Preserving Message Coarsening for Node Classification (BPMC)**，原始发散名为 `EgoTokenMerge-GNN`。它从 ViT token merging/pruning 得到启发，但论文叙事必须避免“把 token merge 搬到图上”的弱表述，改成更具体的主张：节点分类不需要 attend to every neighbor message，而需要一个有限的 local evidence set，压缩冗余同配消息，同时显式保留高差异 boundary messages。

当前 verdict 是 **Weak Go / strict Gate0-only**。没有运行新 pilot，因此没有 empirical signal。若 Gate0 不能超过 `raw_x_lr`、`basis_concat_lr`、`best_single_basis_block_lr`、GCN/GAT/GraphSAGE、BGRL/GraphMAE-lite，以及至少一个 tokenized graph Transformer control，不应立刻否定整条路线；应先做有边界的 Gate miss triage，判断是否是实现、训练、控制组设置或单个方法选择导致。如果存在清晰可修复信号，允许最多 2 次最小 rescue；若仍不能形成 accuracy-first 改进，再停止或 pivot，不进入强基线矩阵、诊断补充或负结果论文。

## Literature Landscape

图节点分类的 GCL/SSL 空间已经很拥挤。本地综述和外部检索显示，近期强相关路线包括：uncertainty-guided augmentation/loss coupling、edge adversarial augmentation、joint spectral augmentation、augmentation-free self-contrast、masked graph autoencoders、graph mixup、graph TTA、多尺度 graph Transformer tokenization 和 heterophily-aware message passing。

对本轮 CV-to-GNN 迁移最关键的查重边界如下：

| 方向 | 已有强相关工作 | 对新 idea 的约束 |
|---|---|---|
| Augmentation + contrastive | UGCL, EDA-GCL, GCL-JAM, GCA, AutoGCL | 不能只提出新的 edge/feature augmentation policy。 |
| Masked modeling | GraphMAE, GraphMAE2, structure-aware curriculum MGAE, TEDMAE | 不能只重建 raw feature、edge 或普通 hidden representation。 |
| Mixup/CutMix | GraphMixup, AGMixup | subgraph/node mixup 已有，必须有明确新机制。 |
| Distillation / DINO | BGRL, graph self-distillation, GraphDINO-style work | 不能只是 EMA teacher + multi-view。 |
| Multi-scale / token graph Transformer | NAGphormer, Tokenphormer, SwapGT, SIGN/GAMLP/MixHop | 新方法必须区别于 hop-token / walk-token / fixed multi-hop concat。 |
| Message dropping / erasing | DropEdge, DropNode, DropMessage, GRAND consistency | 普通 message erasing 不够新。 |
| Test-time adaptation | GraphTTA, MATCHA, ASSESS | TTA 不是本项目当前最佳正向主线。 |

## CV-to-GNN Mapping

| CV Technique | Core Mechanism | Graph Analogue | Expected Node Classification Benefit | Risks | Pilot Design |
|---|---|---|---|---|---|
| ViT token merging/pruning | 合并冗余 token，保留关键 token | 每个节点的 incoming neighbor messages | 减少冗余同配消息，保留 boundary/heterophily evidence | Tokenphormer/SwapGT/NAGphormer 撞车 | BPMC Gate0 |
| Cutout / random erasing | 擦除高贡献或局部区域防捷径 | 擦除高贡献 neighbor message | 降低对 hub 或错误邻居依赖 | DropMessage/EDA-GCL 已近 | 只作 ablation，不作主线 |
| MAE | 高比例 mask + reconstruction | masked edge/message/ego context | 更强自监督表征 | GraphMAE 系列极强 | 除非 delta prediction 明显赢 GraphMAE |
| DINO multi-crop | EMA teacher + local/global crop consistency | local ego crop vs PPR/global crop | 无 negatives，可能形成类簇 | BGRL/GraphDINO/GraphMAE 包装风险 | tiny pilot only |
| FPN | 多尺度 top-down residual fusion | raw/1-hop/2-hop/PPR/community token | 融合同配与异配尺度 | SIGN/GAMLP/MixHop 撞车 | 不推荐作主线 |
| RandAugment/AugMix | 多增强链 + consistency | propagation operator chain mix | 跨同配/异配更稳 | GCA/JOAO/UGCL/AutoGCL 拥挤 | 低优先级插件 |
| Label smoothing/calibration | 防过度自信 | ambiguity-aware smoothing | 改善 boundary nodes | 可能只改 ECE 不改 accuracy | 不推荐主线 |

## Ranked Ideas

| Rank | Idea | CV Source | Status | Rationale |
|---:|---|---|---|---|
| 1 | **BPMC: Boundary-Preserving Message Coarsening** | ViT token merging/pruning | **RECOMMENDED, Gate0-only** | 有机制差异：compress redundant homophilic messages while preserving boundary messages。Novelty 中等，正向潜力中等。 |
| 2 | GraphDINO-MultiCrop | DINO self-distillation + multi-crop | BACKUP / tiny pilot only | 可能减少 false negatives，但很容易被读成 BGRL + better graph views。 |
| 3 | DeltaMAE | MAE + task delta prediction | HOLD | 若完全防 label leakage 且显著赢 GraphMAE/KD 才有意义；默认风险偏高。 |
| 4 | Boundary Message Erasing | Cutout / random erasing | ELIMINATED as main route | DropMessage/DropEdge/EDA-GCL/GRAND consistency 太近，只能作 BPMC ablation。 |
| 5 | Propagation AugMix | AugMix / RandAugment | HOLD | 直观但 augmentation policy 空间拥挤，容易变成 GCA/JOAO/UGCL 变体。 |
| 6 | HardNodeReplay | hard example mining | HOLD | 与 UGCL uncertainty/hard node weighting 近，适合作插件。 |
| 7 | BalancedPrototypeRefine | class-balanced pseudo-label refinement | HOLD | class imbalance/self-training 图学习已有较多工作。 |
| 8 | GraphFPN-Residual | FPN / multi-scale fusion | ELIMINATED as paper | SIGN/GAMLP/MixHop/H2GCN/APPNP/PPRGo 和 Tokenphormer Hop2Token 太近。 |
| 9 | Test-Time EgoNorm | TTA | HOLD | GraphTTA/MATCHA/ASSESS 已强相关，且目标偏 shift robustness。 |
| 10 | EgoDomainRand | domain generalization | HOLD | 如果 clean accuracy 不涨，只能变成 robustness paper。 |
| 11 | AnchorContextCutMix | CutMix/Mixup | ELIMINATED as main route | GraphMixup/AGMixup 已覆盖 node/subgraph mixup。 |
| 12 | AmbiguitySmoothing | label smoothing/calibration | ELIMINATED as main route | 很可能只改善 calibration，不支撑方法主张。 |

## Recommended Idea: BPMC

### Method

**Boundary-Preserving Message Coarsening for Node Classification**:

1. 对每个目标节点 `i`，把每条 incoming edge `j -> i` 的消息编码成 message token，例如 `m_ij = phi(x_i, x_j, edge_attr, structural_stats)`。
2. 在 ego-network 内进行 label-free token coarsening：用 feature similarity、message cosine、degree/homophily proxy 等指标把冗余同配消息合并为少量 consensus prototypes。
3. 同时显式保留少量 high-discrepancy boundary tokens：这些 token 与中心节点、ego 均值或 consensus prototype 差异较大，普通 mean aggregation 最容易把它们抹掉。
4. 用小型 attention/readout 聚合 `[center token, consensus message tokens, boundary message tokens]`，输出节点表示或分类 logits。

### Thesis

Node classification does not need to attend to every neighbor message. It needs a bounded local evidence set: compress redundant homophilic messages into consensus prototypes, while explicitly preserving high-discrepancy boundary messages that averaging would erase.

### Why It Might Improve Node Classification

普通 GNN 聚合把邻居消息等权或软权平均，容易在两类场景出问题：同配区域中大量重复邻居造成冗余和 over-smoothing，异配/边界区域中少量关键反例消息被平均掉。BPMC 的核心不是“加速 token pruning”，而是把 node-wise local evidence budget 变成归纳偏置：冗余消息合并，边界消息保留。

### Novelty Boundary

| Prior | Overlap | BPMC must differ by |
|---|---|---|
| Tokenphormer | 多 token graph Transformer node classification | BPMC 不生成 walk/hop/SGPM token，而是 coarsen per-node incoming message tokens。 |
| NAGphormer / SwapGT | tokenized graph Transformer / token sequence augmentation | BPMC 的核心是 local message budget 和 boundary preservation，不是 token sequence construction。 |
| Redundancy-Free Message Passing | message redundancy | BPMC 必须展示 boundary token preservation 的独立贡献，而不只是减少冗余。 |
| GAT / heterophily-aware attention | edge/message reweighting | BPMC 不是单边权重，而是 coarsening redundant messages into prototypes + preserving high-discrepancy messages。 |
| SIGN/GAMLP/MixHop | multi-hop feature concat/fusion | BPMC 在每个 ego 的 message level 操作，不是固定 propagation basis concat。 |
| DropMessage/DropEdge | message/edge dropping | BPMC 保留 boundary messages，不是随机或贡献式删除。 |

### Strict Gate0 + Bounded Rescue Plan

**Datasets**:

- Homophily: Cora, CiteSeer, PubMed.
- Heterophily / low homophily: Actor, Chameleon, Squirrel.
- Use fixed local protocols where available: random 10/10/80 for homophily, Geom-GCN 48/32/20 for heterophily.

**Baselines / killers**:

- `raw_x_lr`
- `basis_concat_lr`
- `best_single_basis_block_lr`
- GCN, GAT, GraphSAGE
- full neighbor attention variant without coarsening
- random coarsening
- coarsening without boundary preservation
- boundary tokens only
- BGRL-lite, GraphMAE-lite, GRACE-lite if using SSL/frozen embedding evaluation
- Tokenphormer or a lightweight tokenized graph Transformer control if feasible

**BPMC variants**:

- `bpmc_k2`
- `bpmc_k4`
- `bpmc_no_boundary`
- `bpmc_random_merge`
- `bpmc_full_attention`
- `bpmc_consensus_only`
- `bpmc_boundary_only`

**PASS only if all hold**:

- Macro mean beats `max(raw_x_lr, basis_concat_lr, best_single_basis_block_lr)` by at least +0.5pp on Gate0.
- At least 4/6 datasets improve over the best direct control.
- At least 2/3 heterophily datasets improve.
- `bpmc_k2/k4` beats `full_attention` or matches it with meaningfully lower compute.
- `no_boundary` and `random_merge` are clearly worse than full BPMC.
- Gains are not explained by parameter count; match params with attention/control variants.

**Gate miss if any hold**:

- `basis_concat_lr` or full attention matches BPMC.
- Gains appear only on one dataset or only under one tuned `K`.
- Boundary preservation ablation does not matter.
- Method needs label-derived homophily or test-label leakage.
- The result is only speed/efficiency without accuracy gain.

Gate miss 之后先分型，不立即放弃。允许 rescue 的前提是至少有一个可修复信号，例如：full BPMC 在多个数据集上优于 `random_merge/no_boundary`，macro mean 接近 direct-control threshold 但有少数数据集 collapse，或 boundary scoring / coarsening metric / token budget 明显设错。Rescue 最多 2 轮，每轮必须写清一个 hypothesis、一个最小改动和一个预期结果，并用同一 Gate0 comparison set 复测。若 rescue 后仍被 direct controls/full attention 追平，boundary ablation 仍无效，或收益依赖 dataset-specific tuning，则停止或 pivot。

## Deep Review Summary

Codex reviewer `019ee62b-b73a-7e00-ba7a-dca95ceaeac7` rated BPMC:

- Novelty: 5/10
- Positive-method potential: 6/10
- Verdict: Weak Go / strict Gate0

The reviewer explicitly warned that all candidates are risky. The defensible path is to narrow the thesis to **boundary-preserving local message budget** and treat Gate0 failure as a bounded triage point: rescue only if the failure has a concrete fix and partial positive signal, otherwise stop or pivot.

## Eliminated / Demoted Ideas

| Route | Status | Reason |
|---|---|---|
| ACR-GCL | stopped | Gate0 does not support broad method improvement. |
| GateMix-GCL | stopped | Gate0 accuracy-first fail. |
| GSC-GCL | stopped | Gate0 fail, no accuracy signal. |
| RawSafe TRAIL-SSL | stopped | Gate0 fail, macro mean far below direct controls. |
| ProbeSketch-SSL | stopped | Gate0 fail on Cora; far below basis and SSL controls. |
| DeltaMAE | hold | Too close to GraphMAE/KD unless empirical signal is surprisingly strong. |
| Boundary Message Erasing | eliminated as main | Too close to DropMessage/DropEdge/EDA-GCL. |
| GraphFPN-Residual | eliminated as main | Too close to SIGN/GAMLP/MixHop/NAGphormer. |
| AnchorContextCutMix | eliminated as main | Too close to GraphMixup/AGMixup. |

## Refined Proposal

- Proposal: `refine-logs/FINAL_PROPOSAL.md`
- Review summary: `refine-logs/REVIEW_SUMMARY.md`
- Experiment plan: `refine-logs/EXPERIMENT_PLAN.md`
- Tracker: `refine-logs/EXPERIMENT_TRACKER.md`
- Pipeline summary: `refine-logs/PIPELINE_SUMMARY.md`

## Sources Used

- [UGCL, IJCAI 2025](https://www.ijcai.org/proceedings/2025/629)
- [EDA-GCL, AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/39085)
- [Structure-aware Curriculum Masked Graph Autoencoder, ICML 2025](https://proceedings.mlr.press/v267/li25ct.html)
- [Tokenphormer, arXiv 2024 / AAAI 2025](https://arxiv.org/abs/2412.15302)
- [AGMixup, arXiv 2024](https://arxiv.org/abs/2412.08144)
- [DoG, arXiv 2025](https://arxiv.org/abs/2503.12563)
- [MATCHA, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/8f41d5802bea87ab45425fbcf78349c0-Paper-Conference.pdf)
- [mixup, ICLR 2018](https://arxiv.org/abs/1710.09412)
- [CutMix, ICCV 2019](https://arxiv.org/abs/1905.04899)
- [MAE, CVPR 2022](https://arxiv.org/abs/2111.06377)
- [DINO, ICCV 2021](https://arxiv.org/abs/2104.14294)
- [RandAugment, NeurIPS 2020](https://arxiv.org/abs/1909.13719)
- [CASSLE / augmentation-aware conditioned projector](https://openreview.net/forum?id=WO4BCqEyWc)
- Local: `research-wiki/query_pack.md`, `literature/gcl-node-classification-review.md`, `benchmark/gcl_node_classification_2025_2026_random10_10_80_and_geomgcn.md`

## Next Steps

1. Implement a minimal BPMC Gate0 in `experiments/bpmc_message_coarsening/`.
2. Run single-split smoke on Cora, CiteSeer, Actor, Chameleon, Squirrel first.
3. If smoke misses Gate0, run Gate miss triage and allow at most 2 minimal rescue iterations if there is a concrete fixable hypothesis.
4. If positive after original or rescued Gate0, expand to 3-5 seeds/splits and run `/result-to-claim` before any paper planning.

## 下一步命令

```text
[$experiment-bridge](/root/aris_repo/skills/skills-codex/experiment-bridge/SKILL.md) 基于 BPMC strict Gate0 EXPERIMENT_PLAN，实现并运行 M0/M1 pilot
```
