# Research Wiki Query Pack

_Auto-generated. Do not edit._

## Open Gaps
# Gap Map

_Field gaps with stable IDs._

## GCL-GAP-001: Semantic-preserving graph augmentation

Random perturbations can destroy task semantics, especially in molecular, directed, text-attributed, and heterophilic graphs. Need augmentation metrics, rationale-preserving views, and semantic-drift tests.

## GCL-GAP-002: Heterophily-aware and node-adaptive contrastive views

Many GCL pipelines inherit low-pass encoders and homophily-biased positives. AF-GCL, PolyGCL, ROSEN, and GCL-JAM help, but fixed fusion can miss mixed local homophily. Need node-wise spectral policies.

## GCL-GAP-003: Reliable hard negatives for graph contrastive learning

Hard negatives sharpen representations, but structurally close nodes/graphs may share semantics. Need uncertainty-aware mining, semantic filters, and protocols separating hard from false negatives.

## GCL-GAP-004: LLM-guided augmentation for text-attributed graphs

LLM-generated views for text-attributed graphs may introduce drift, hidden supervision, or prompt sensitivity. Need leakage checks, alignment metrics, and non-LLM ablations.

## GCL-GAP-005: Reproducible heterophily evaluation protocols
## Failed Ideas (avoid repeating)
- **ACR-GCL: Anti-Confirmation Semantic Rewiring for Graph Contrastive Learning**: 不再推荐作为新的方法提升型 idea 继续推进。Gate 0 后应按诊断/负结果方向 hold，或停止该方法路线。 2026-06-20 result-to-claim 更新：M1 与 targeted fix 结果只支持“降低语义重连自确认率”的窄机制 claim，不支持“通用提升节点分类”的方法 claim。继续推进前必须先通过 Gate 0：解释并验证低自确认率如何转化为 Actor/Chameleon 上的分类收益。
- **GateMix-GCL: Feature-Graph Reliability Gated Graph Contrastive Learning**: Stopped after Gate 0 M0/M1. The accuracy-first M1 verdict is **Gate0-FAIL**, so this route should not proceed to full main experiments, strong baseline matrices, diagnostic supplements, or a negative-result paper.
- **GSC-GCL: Graph Similarity-Calibrated Graph Contrastive Learning**: Gate 0 已失败，停止作为正向方法论文推进。最新结果见 `refine-logs/EXPERIMENT_RESULTS.md`：Actor -0.066pp、Chameleon +0.000pp、CiteSeer +0.189pp、Cora +0.031pp、Squirrel -0.096pp，未达到 accuracy-first gate。下一步 pivot 到 GateMix-GCL。
- **ProbeSketch-SSL: Linear-Probe-Preserving Sketching for Graph Self-Supervised Learning**: Current verdict: **Gate0-FAIL / stopped after Cora M1 partial**. ProbeSketch is no longer the active positive-method candidate.
- **RawSafe TRAIL-SSL: Raw-Safe Diffusion Trajectory Response Autoencoding**: Gate 0 completed. Verdict: **Gate0-FAIL**. RawSafe TRAIL-SSL is stopped under the project objective. Do not run M1-Abl, full main experiments, strong baseline matrices, diagnostic supplements,
## Key Papers (61 total)
- [paper:anonymous2025_less_is_more_simple_gcl] Less is More: Towards Simple Graph Contrastive Learning: For heterophilic graphs, simple complementary views from node features and structural features may outperform complex augmentation, encoders,
- [paper:anonymous2025_lowrank_gcl_noisy_node_classification] Low-Rank Graph Contrastive Learning for Noisy Node Classification: Train a low-rank GCL encoder with prototypical contrastive learning, then classify nodes transductively from the robust features.
- [paper:bielak2021_graph_barlow_twins] Graph Barlow Twins: A self-supervised representation learning framework for graphs: Adapts Barlow Twins redundancy reduction to self-supervised graph representation learning.
- [paper:cai2023_lightgcl_simple_yet] LightGCL: Simple Yet Effective Graph Contrastive Learning for Recommendation: Uses SVD-based global collaborative augmentation for sparse graph recommendation.
- [paper:chen2020_learning_node_representations] Learning Node Representations against Perturbations: Learns node representations robust to perturbations with a stability-identifiability contrastive objective.
- [paper:chen2024_polygcl_graph_contrastive] PolyGCL: Graph Contrastive Learning via Learnable Spectral Polynomial Filters: PolyGCL contrasts learnable low-pass and high-pass spectral views to improve GCL on both homophilic and heterophilic graphs.
- [paper:chen2025_beyond_homophily_graph] Beyond Homophily: Graph Contrastive Learning with Macro-Micro Message Passing: Uses macro/micro message passing to improve GCL on heterophilic graphs.
- [paper:chen2025_improving_graph_contrastive] Improving Graph Contrastive Learning with Community Structure: Uses community structures to reduce node-pair contrast cost and capture essential structure information.
## Recent Relationships (115 total)
  idea:bpmc_boundary_message_coarsening --supersedes--> idea:probesketch_ssl
  idea:bpmc_boundary_message_coarsening --inspired_by--> paper:tokenphormer_structure_aware_multi_token_graph_transformer
  idea:bpmc_boundary_message_coarsening --addresses_gap--> gap:GCL-GAP-005
  idea:bpmc_boundary_message_coarsening --addresses_gap--> gap:GCL-GAP-002
  exp:probesketch_ssl_gate0_20260621 --invalidates--> idea:probesketch_ssl
  idea:probesketch_ssl --tested_by--> exp:probesketch_ssl_gate0_20260621
  idea:probesketch_ssl --addresses_gap--> gap:GCL-GAP-002
  idea:probesketch_ssl --addresses_gap--> gap:GCL-GAP-005
  idea:probesketch_ssl --inspired_by--> paper:cai2023_lightgcl_simple_yet
  idea:probesketch_ssl --inspired_by--> paper:hou2022_graphmae_selfsupervised_masked
  idea:probesketch_ssl --inspired_by--> paper:chen2024_polygcl_graph_contrastive
