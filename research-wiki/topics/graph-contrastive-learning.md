---
type: topic
node_id: topic:graph_contrastive_learning
title: "Graph Contrastive Learning"
aliases: ["GCL", "图对比学习", "graph self-supervised learning"]
sources_used: ["local-pdf-scan", "arxiv", "openreview", "web"]
sources_attempted: ["semantic-scholar-http-429"]
sources_skipped: ["zotero-not-requested", "obsidian-not-requested", "deepxiv-not-requested", "exa-not-requested"]
paper_count: 39
detail_report: "../../literature/graph-contrastive-learning-review.md"
pdf_manifest: "../../literature/pdf_manifest.tsv"
updated: "2026-06-18T00:00:00Z"
---

# Graph Contrastive Learning

## Search Receipt

- Topic: 图对比学习 / Graph Contrastive Learning and related graph self-supervised learning.
- Detailed project note: [graph-contrastive-learning-review.md](../../literature/graph-contrastive-learning-review.md).
- Local PDF library: `literature/pdfs/` contains 15 inspected PDFs; manifest: [pdf_manifest.tsv](../../literature/pdf_manifest.tsv).
- Sources used: local PDF scan, arXiv helper, OpenReview helper, web search.
- Semantic Scholar: attempted but rate-limited with HTTP 429; not used as an authoritative metadata source in this round.

## Landscape Summary

Graph Contrastive Learning learns graph representations by constructing multiple views and maximizing agreement between related views. Early foundations include DGI, GMI, MVGRL, and GCC, which use local-global mutual information, graph diffusion, and cross-network subgraph discrimination. GraphCL and GRACE/GCA turned stochastic graph augmentation into the dominant recipe.

The field's central bottleneck is view quality. Random edge/node/feature perturbations can work on homophilic benchmarks but may destroy semantics in molecules, directed graphs, text-attributed graphs, recommendation graphs, and heterophilic networks. This motivated adaptive augmentation, automated augmentation, adversarial augmentation, rationale-aware views, and information-aware objectives.

Recent work increasingly focuses on heterophily, spectral signals, and reliability. AF-GCL, HLCL, PolyGCL, ROSEN, GCL-JAM, GRASS, M3P-GCL, EPAGCL, and UGCL are especially relevant when evaluating node classification under low homophily or noisy topology. Generative graph SSL methods such as GraphMAE/GraphMAE2 should be treated as serious competing baselines rather than peripheral related work.

## 39-Paper Matrix

| # | Paper | Venue / Status | Theme | Relevance |
|---:|---|---|---|---|
| 1 | [Deep Graph Infomax](../papers/velikovi2018_deep_graph_infomax.md) | ICLR 2019 | MI foundation | Foundational node-level graph SSL. |
| 2 | Graphical Mutual Information Maximization | WWW 2020 | MI foundation | Extends MI to graph input/output information. |
| 3 | [MVGRL](../papers/hassani2020_contrastive_multiview_representation.md) | ICML 2020 | Multi-view | Diffusion-view baseline for node/graph tasks. |
| 4 | GCC | KDD 2020 | Pretraining | Cross-network subgraph contrastive pretraining. |
| 5 | [GraphCL](../papers/you2020_graph_contrastive_learning.md) | NeurIPS 2020 | Augmentation | Canonical graph-level augmentation baseline. |
| 6 | GRACE | arXiv / code line | Node-level GCL | Standard node-level SimCLR-style baseline. |
| 7 | [GCA](../papers/zhu2020_graph_contrastive_learning.md) | WWW 2021 | Adaptive augmentation | Centrality/feature-importance-aware perturbation. |
| 8 | [JOAO](../papers/you2021_graph_contrastive_learning.md) | ICML 2021 | Auto augmentation | Bi-level augmentation selection. |
| 9 | [AD-GCL](../papers/suresh2021_adversarial_graph_augmentation.md) | NeurIPS 2021 | Adversarial augmentation | Learns trainable edge-dropping views. |
| 10 | [PyGCL empirical study](../papers/zhu2021_empirical_study_graph.md) | NeurIPS Datasets 2021 | Empirical recipe | Best design/evaluation reference. |
| 11 | InfoGCL | NeurIPS 2021 | Information bottleneck | Explains task-relevant information preservation. |
| 12 | Directed GCL | NeurIPS 2021 | Directed graphs | Preserves directional structure via Laplacian perturbation. |
| 13 | CCA-SSG | NeurIPS 2021 | Negative-free | Feature-level CCA-style objective. |
| 14 | Graph Barlow Twins | KBS / arXiv 2021-2022 | Negative-free | Redundancy-reduction graph SSL. |
| 15 | [BGRL](../papers/thakoor2021_largescale_representation_learning.md) | ICLR 2022 | Bootstrap SSL | Scalable no-negative baseline. |
| 16 | SUGRL | AAAI 2022 | Simple SSL | Efficient multiplet-loss baseline. |
| 17 | RGCL | ICML/arXiv 2022 | Rationale-aware | Semantic-preserving rationale views. |
| 18 | CM-GCL | NeurIPS 2022 | Imbalanced / multimodal | Node-text contrast for imbalanced node classification. |
| 19 | [AF-GCL](../papers/wang2022_augmentationfree_graph_contrastive.md) | arXiv 2022 | Augmentation-free / spectral | Explains heterophily failure of random augmentation. |
| 20 | GraphMAE | KDD/arXiv 2022 | Generative SSL | Strong non-contrastive competitor. |
| 21 | XSimGCL | arXiv/TKDE line 2022-2023 | Recommendation | Embedding-noise contrast without graph augmentation. |
| 22 | LightGCL | ICLR 2023 | Recommendation | SVD-based global collaborative view. |
| 23 | G-Censor | ICLR 2023 submission | Counterfactual views | Idea source for task-aware views; verify status before baseline use. |
| 24 | HLCL | PMLR/TMLR line 2024 | Heterophily / filters | Low/high-pass graph filters under heterophily. |
| 25 | Universal GCL with Laplacian Perturbation | UAI 2023 | Spectral perturbation | Relevant for signed/directed/spectral graph types. |
| 26 | GraphMAE2 | WWW 2023 | Generative SSL | Strong decoding-enhanced masked graph baseline. |
| 27 | GLATE | OpenReview line | Loss / temperature | Dynamic InfoNCE temperature via uniformity/separation. |
| 28 | Adversarial Robustness of GCL | arXiv 2023 | Robustness | Evaluation protocol for structural attacks. |
| 29 | [PolyGCL](../papers/chen2024_polygcl_graph_contrastive.md) | ICLR 2024 Spotlight | Spectral / heterophily | Learnable low/high-pass polynomial views. |
| 30 | [ROSEN](../papers/zhuo2024_graph_contrastive_learning.md) | WWW 2024 | Universality / positives | Reliable positive selection via block-diagonal inference. |
| 31 | [GAugLLM](../papers/fang2024_gaugllm_improving_graph.md) | KDD/arXiv 2024 | Text-attributed graph / LLM | LLM-guided feature and edge augmentation. |
| 32 | [GCL Survey](../papers/ju2024_towards_graph_contrastive.md) | arXiv 2024 | Survey | Taxonomy backbone for related work. |
| 33 | [GCL-JAM](../papers/yang2025_graph_contrastive_learning.md) | AAAI 2025 | Joint spectral augmentation | Couples node attributes and topology in spectral view design. |
| 34 | IGCL-CS | UAI 2025 | Community structure | Efficient community-level contrast. |
| 35 | UGCL | IJCAI 2025 | Uncertainty-guided | Uncertainty-weighted multi-scale augmentation. |
| 36 | GRASS | IJCAI 2025 | Universal self-contrast | Augmentation-free self-contrast for homophily/heterophily. |
| 37 | M3P-GCL | AAAI 2025 | Macro/micro propagation | Heterophily-aware macro-micro message passing. |
| 38 | EPAGCL | AAAI 2025 | Edge augmentation theory | Explains edge dropping vs adding through Error Passing Rate. |
| 39 | [Khan-GCL](../papers/wang2025_khangcl_kolmogorovarnold_network.md) | arXiv 2025 | Hard negatives / KAN | Uses KAN coefficient information to construct semantically meaningful hard negatives. |

## Theme Grouping

| Theme | Papers | Design Signal |
|---|---|---|
| MI and multi-view roots | DGI, GMI, MVGRL, GCC | Graph SSL began as information preservation and subgraph discrimination. |
| Augmentation-centric GCL | GraphCL, GRACE/GCA, JOAO, AD-GCL, PyGCL, InfoGCL | Most early gains come from better graph view construction. |
| Negative-free / simplified SSL | BGRL, CCA-SSG, Graph Barlow Twins, SUGRL | Negatives and heavy augmentations are often optional, not fundamental. |
| Generative competitors | GraphMAE, GraphMAE2 | Masked graph autoencoding is a strong baseline for graph SSL. |
| Heterophily and spectral GCL | AF-GCL, HLCL, PolyGCL, ROSEN, GCL-JAM, GRASS, M3P-GCL | Modern GCL must preserve both low- and high-frequency signals. |
| Domain-specific GCL | XSimGCL, LightGCL, CM-GCL, GAugLLM | Recommendation, imbalance, and text-attributed graphs need tailored views. |
| Reliability / theory | GLATE, adversarial robustness, EPAGCL, IGCL-CS, UGCL, Khan-GCL | Recent work studies temperature, robustness, edge-policy, efficiency, uncertainty, and hard negatives. |

## Consensus

- View quality is the central bottleneck; stronger perturbation is not automatically better.
- GCL is often homophily-biased unless the encoder/view/objective explicitly preserves high-frequency information.
- Negative-free and generative graph SSL baselines are now strong enough to require inclusion in fair comparisons.
- The evaluation protocol matters: split, linear evaluator, backbone, augmentation budget, and homophily level can change conclusions.

## Open Gaps

- Node-wise adaptive spectral fusion remains underdeveloped relative to global polynomial filters.
- Semantic preservation is usually inferred from downstream accuracy rather than directly measured.
- Hard-negative mining and false-negative avoidance are still fragile on graphs with class overlap.
- LLM-guided graph augmentation needs leakage, prompt-stability, and semantic-drift controls.
- Heterophily benchmarks still lack fully standardized protocols across GCL papers.

## Follow-Up Reading Priority

1. PolyGCL, AF-GCL, HLCL, ROSEN, GCL-JAM, GRASS, and M3P-GCL for heterophily/spectral mechanisms.
2. PyGCL empirical study, BGRL, CCA-SSG, SUGRL, GraphMAE, and GraphMAE2 for fair baseline setup.
3. EPAGCL, UGCL, IGCL-CS, and GLATE for recent augmentation/loss theory.
4. GAugLLM if the project uses text-attributed graphs; XSimGCL/LightGCL if the graph is recommendation-style.
