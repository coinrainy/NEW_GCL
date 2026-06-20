---
topic: "Graph Contrastive Learning"
aliases: ["GCL", "图对比学习", "graph self-supervised learning"]
updated: "2026-06-18"
paper_count: 39
sources_used: ["local-pdf-scan", "arxiv", "openreview", "web", "semantic-scholar-attempted-rate-limited"]
pdf_manifest: "pdf_manifest.tsv"
wiki_topic: "../research-wiki/topics/graph-contrastive-learning.md"
---

# Graph Contrastive Learning Literature Review

## Search Receipt

- Scope: 图对比学习（Graph Contrastive Learning, GCL）及邻近图自监督学习方向，包括生成式图 SSL、异配/频谱 GCL、推荐/文本属性图/鲁棒性等应用分支。
- Local PDFs: `literature/pdfs/` 中已有 15 篇 PDF，已用 `pypdf` 抽取前 3 页核对标题、摘要和核心贡献。
- External sources: arXiv helper、OpenReview helper、网页检索。Semantic Scholar helper 尝试调用但返回 HTTP 429，未作为主要来源。
- Zotero / Obsidian: 本轮未显式请求，当前工具上下文也未提供对应 MCP，故跳过。
- Output: 本文件给出 38 篇结构化调研表；项目 wiki 同步更新在 `research-wiki/topics/graph-contrastive-learning.md`。

## Landscape Summary

GCL 的主线可以概括为“构造视图，然后最大化相同语义对象在不同视图中的一致性”。DGI、GMI、MVGRL 和 GCC 是早期图 SSL / 图对比预训练的重要根系：它们分别从局部-全局互信息、输入-输出图信息保持、多视图扩散、跨网络子图实例判别等角度证明，无标签图数据中已经有可利用的监督信号。GraphCL 和 GRACE/GCA 之后，随机或自适应图增强成为默认范式。

但 GCL 的关键瓶颈始终是视图质量。随机删边、遮蔽属性、丢节点、抽子图在常见同配图上通常有效，却可能在分子图、异配图、文本属性图、动态图、推荐二部图上破坏语义。于是 2021-2023 年出现了自动增强、对抗增强、rationale-aware 增强、信息瓶颈、负样本修正、无负样本/去相关目标等方向。

2024 之后，异配性和频谱视角明显升温。AF-GCL 解释了随机增强偏向保留低频信号、可能伤害异配图；HLCL、PolyGCL、ROSEN、GCL-JAM、M3P-GCL、GRASS 等进一步把低/高频、可靠正样本、宏观/微观传播、属性-拓扑耦合作为核心设计变量。对当前项目而言，若任务涉及节点分类、异配图或文本属性图，应优先关注这一组论文，而不是只复现早期 GraphCL/GCA。

邻近领域也很重要：GraphMAE/GraphMAE2 代表生成式图 SSL 对 GCL 的挑战，BGRL/Graph Barlow Twins/CCA-SSG/SUGRL 代表减少负样本、复杂增强或判别器的简化趋势；XSimGCL/LightGCL 说明推荐系统中的 GCL 可能不需要显式图结构增强；GAugLLM 则把 LLM 作为文本属性图增强器，但需要额外检查语义漂移和标签泄漏。

## Paper Table

| # | Paper | Venue / Status | Method | Key Result / Claim | Relevance to Us | Source |
|---:|---|---|---|---|---|---|
| 1 | Deep Graph Infomax, Veličković et al., 2019 | ICLR 2019 | Local-global mutual information maximization between node patches and graph summary. | Strong unsupervised node representations without random-walk objectives. | Foundational graph SSL baseline for node-level tasks. | OpenReview: https://openreview.net/forum?id=rklz9iAcKQ; local PDF: `pdfs/1809.10341.pdf` |
| 2 | Graph Representation Learning via Graphical Mutual Information Maximization, Peng et al., 2020 | WWW 2020 | Maximizes graphical mutual information between input graph and encoded representations. | Extends mutual-information SSL to both features and topology. | Useful historical bridge between DGI-style MI and later GCL. | arXiv: https://arxiv.org/abs/2002.01169 |
| 3 | Contrastive Multi-View Representation Learning on Graphs (MVGRL), Hassani and Khasahmadi, 2020 | ICML 2020 | Contrasts first-order neighborhood and graph diffusion views. | Reports strong linear-evaluation results across node and graph classification. | Classic multi-view baseline; diffusion view remains important. | arXiv: https://arxiv.org/abs/2006.05582; local PDF: `pdfs/2006.05582.pdf` |
| 4 | GCC: Graph Contrastive Coding for GNN Pre-Training, Qiu et al., 2020 | KDD 2020 | Subgraph instance discrimination across multiple source networks. | Shows transferable structural pretraining across graph datasets. | Relevant if we want pretrain/fine-tune instead of per-dataset SSL. | arXiv: https://arxiv.org/abs/2006.09963 |
| 5 | Graph Contrastive Learning with Augmentations (GraphCL), You et al., 2020 | NeurIPS 2020 | Node dropping, edge perturbation, attribute masking, and subgraph sampling. | Establishes graph augmentation as a general graph-level GCL recipe. | Canonical graph-level GCL baseline. | NeurIPS: https://proceedings.neurips.cc/paper/2020/hash/3fe230348e9a12c13120749e3f9fa4cd-Abstract.html; local PDF: `pdfs/2010.13902.pdf` |
| 6 | Deep Graph Contrastive Representation Learning (GRACE), Zhu et al., 2020 | arXiv / code line | SimCLR-style node-level contrast with stochastic edge and feature corruption. | Becomes a standard node-level contrastive baseline used by later papers. | Baseline for node classification and ablations. | arXiv/GCA line: https://arxiv.org/abs/2010.14945; code: https://github.com/CRIPAC-DIG/GRACE |
| 7 | Graph Contrastive Learning with Adaptive Augmentation (GCA), Zhu et al., 2021 | WWW 2021 | Centrality-aware topology augmentation and feature-importance-aware masking. | Improves over uniform perturbations on node classification. | Key example of graph-prior-guided augmentation. | arXiv: https://arxiv.org/abs/2010.14945; local PDF: `pdfs/2010.14945.pdf` |
| 8 | Graph Contrastive Learning Automated (JOAO), You et al., 2021 | ICML 2021 | Bi-level optimization to choose augmentation distributions. | Reduces manual dataset-specific augmentation tuning. | Useful if augmentation choice is a hyperparameter bottleneck. | PMLR: https://proceedings.mlr.press/v139/you21a.html; local PDF: `pdfs/you2021_graph_contrastive_learning_automated.pdf` |
| 9 | Adversarial Graph Augmentation to Improve GCL (AD-GCL), Suresh et al., 2021 | NeurIPS 2021 | Trainable adversarial edge-dropping augmentation. | Reports gains in unsupervised, transfer, and semi-supervised settings. | Connects GCL view design to minimal sufficient information. | OpenReview: https://openreview.net/forum?id=ioyq7NsR1KJ; local PDF: `pdfs/suresh2021_adversarial_graph_augmentation.pdf` |
| 10 | An Empirical Study of Graph Contrastive Learning / PyGCL, Zhu et al., 2021 | NeurIPS Datasets and Benchmarks 2021 | Controlled study of augmentations, contrast modes, objectives, negative mining. | Finds topology sparsification often helps; task granularity matters. | Best practical guide for designing fair GCL experiments. | OpenReview: https://openreview.net/forum?id=UuUbIYnHKO; local PDF: `pdfs/zhu2021_empirical_study_graph_contrastive_learning.pdf` |
| 11 | InfoGCL: Information-Aware Graph Contrastive Learning, Xu et al., 2021 | NeurIPS 2021 | Information bottleneck view of augmentation, encoding, and contrasting modules. | Unifies many GCL methods and proposes task-relevant information preservation. | Useful theory line for explaining why augmentations help/hurt. | OpenReview: https://openreview.net/forum?id=519VBzfEaKW |
| 12 | Directed Graph Contrastive Learning, Tong et al., 2021 | NeurIPS 2021 | Laplacian perturbation and curriculum over directed graph views. | Targets directed graphs without destroying directional structure. | Relevant if graphs are directed or asymmetric. | OpenReview: https://openreview.net/forum?id=yLEcG62ANX |
| 13 | From CCA to Self-Supervised Graph Neural Networks (CCA-SSG), Zhang et al., 2021 | NeurIPS 2021 | Feature-level CCA-inspired objective on two augmented graph views. | Avoids instance-level discrimination and reduces complexity. | Strong negative-free / decorrelation baseline. | OpenReview: https://openreview.net/forum?id=X3TdREzbZN |
| 14 | Graph Barlow Twins, Bielak et al., 2021/2022 | Knowledge-Based Systems / arXiv | Cross-correlation redundancy reduction for graph SSL. | Removes negative sampling and complex asymmetry used by some SSL methods. | Good baseline for “no negatives” comparison. | arXiv: https://arxiv.org/abs/2106.02466 |
| 15 | Large-Scale Representation Learning on Graphs via Bootstrapping (BGRL), Thakoor et al., 2022 | ICLR 2022 | Bootstrap / EMA target encoder without negatives. | Reduces memory and scales to very large graphs. | Strong scalable baseline for large node classification. | OpenReview: https://openreview.net/forum?id=0UXT6PpRpW; local PDF: `pdfs/2102.06514.pdf` |
| 16 | Simple Unsupervised Graph Representation Learning (SUGRL), Mo et al., 2022 | AAAI 2022 | Multiplet loss using structural and neighbor information. | Emphasizes simplicity and efficiency without heavy augmentation/discriminators. | Useful “simple baseline” check before complex methods. | AAAI: https://ojs.aaai.org/index.php/AAAI/article/view/20748 |
| 17 | Let Invariant Rationale Discovery Inspire GCL (RGCL), Li et al., 2022 | ICML 2022 / arXiv | Learns rationale-aware augmented graph views. | Aims to preserve salient semantic substructures. | Important for semantic-preserving augmentation. | arXiv: https://arxiv.org/abs/2206.07869 |
| 18 | Co-Modality Graph Contrastive Learning (CM-GCL), Qian et al., 2022 | NeurIPS 2022 | Node-text inter-modality and intra-modality contrast with pruning for imbalance. | Targets imbalanced node classification with multimodal signals. | Related if label imbalance or node text appears. | OpenReview: https://openreview.net/forum?id=f_kvHrM4Q0 |
| 19 | Augmentation-Free GCL with Performance Guarantee (AF-GCL), Wang et al., 2022 | arXiv preprint | Uses GNN-aggregated features as self-supervision; spectral analysis of augmentation. | Explains low-frequency bias and heterophily failure of random augmentation. | Core motivation for heterophily-aware GCL. | arXiv: https://arxiv.org/abs/2204.04874; local PDF: `pdfs/2204.04874.pdf` |
| 20 | GraphMAE, Hou et al., 2022 | KDD 2022 / arXiv | Masked node-feature reconstruction with scaled cosine error. | Shows generative graph SSL can beat or match contrastive baselines. | Important non-GCL competing paradigm. | arXiv: https://arxiv.org/abs/2205.10803 |
| 21 | XSimGCL, Yu et al., 2022/2023 | TKDE / arXiv | Replaces graph augmentations in recommendation with embedding-noise views. | Finds explicit graph augmentation may be unnecessary in sparse recommendation. | Application-specific counterexample to augmentation orthodoxy. | arXiv: https://arxiv.org/abs/2209.02544 |
| 22 | LightGCL, Cai et al., 2023 | ICLR 2023 | SVD-based global collaborative augmentation for recommendation. | Improves robustness under sparsity and popularity bias. | Useful if graph is user-item / bipartite recommendation. | OpenReview: https://openreview.net/forum?id=FKXVK9dyMM |
| 23 | G-Censor, Lin et al., 2023 | ICLR 2023 submission / not stable as peer-reviewed | Task-oriented counterfactual positive/negative views. | Proposes task-aware view construction for node property prediction. | Idea source, but should not be treated as established baseline. | OpenReview: https://openreview.net/forum?id=LiWGbK8_iOB |
| 24 | GraphCL under Heterophily via Graph Filters (HLCL), Yang and Mirzasoleiman, 2024 | TMLR / arXiv line | Separates homophilic and heterophilic subgraphs; low/high-pass filtering. | Reports improvements on heterophilic benchmarks. | Directly relevant for low-homophily node classification. | PMLR: https://proceedings.mlr.press/v244/yang24a.html |
| 25 | Universal GCL with a Novel Laplacian Perturbation, Ko et al., 2023 | UAI 2023 | Magnetic/Laplacian perturbation for diverse graph types. | Extends GCL to multiple graph types and link sign prediction. | Relevant for signed/directed/spectral augmentation ideas. | OpenReview: https://openreview.net/forum?id=YBYh0tNtm5 |
| 26 | GraphMAE2, Hou et al., 2023 | WWW 2023 | Decoding-enhanced masked graph autoencoder. | Strengthens generative SSL and compares with GRACE/BGRL/CCA-SSG. | Strong non-contrastive baseline. | PDF: https://keg.cs.tsinghua.edu.cn/jietang/publications/WWW23-Hou-GraphMAE2.pdf |
| 27 | GLATE: Rethinking Temperature in GCL, Xu et al., 2022/2023 | OpenReview / ICLR submission line | Dynamically adjusts InfoNCE temperature via global uniformity/local separation. | Studies a core GCL hyperparameter often tuned ad hoc. | Useful for loss-level ablation. | OpenReview: https://openreview.net/forum?id=vnOHGQY4FP1 |
| 28 | On the Adversarial Robustness of GCL Methods, Guerranti et al., 2023 | arXiv preprint | Adaptive graph-structure attack protocol for GCL models. | Questions whether GCL inherits robustness benefits from vision CL. | Good robustness evaluation reference. | arXiv: https://arxiv.org/abs/2311.17853 |
| 29 | PolyGCL, Chen et al., 2024 | ICLR 2024 Spotlight | Learnable spectral polynomial filters generate low-pass and high-pass views. | Improves across homophilic and heterophilic graphs. | Key spectral GCL baseline. | OpenReview: https://openreview.net/forum?id=y21ZO6M86t; local PDF: `pdfs/chen2024_polygcl.pdf` |
| 30 | Graph Contrastive Learning Reimagined: Exploring Universality (ROSEN), Zhuo et al., 2024 | WWW 2024 | Infers local block-diagonal structures to select reliable positives. | Addresses GCL universality under heterophily. | Strong positive-pair-selection direction. | OpenReview: https://openreview.net/forum?id=MsQd9Gi33L; local PDF: `pdfs/zhuo2024_rosen.pdf` |
| 31 | GAugLLM, Fang et al., 2024 | KDD 2024 / arXiv | LLM-guided text feature and edge augmentation for text-attributed graphs. | Works as a plug-in augmentation for leading contrastive methods. | Important for TAG + LLM settings, but leakage checks needed. | arXiv: https://arxiv.org/abs/2406.11945; local PDF: `pdfs/2406.11945.pdf` |
| 32 | Towards Graph Contrastive Learning: A Survey and Beyond, Ju et al., 2024 | arXiv survey | Surveys augmentation, contrastive modes, objectives, applications, and extensions. | Provides a field taxonomy and future directions. | Survey backbone for related work writing. | arXiv: https://arxiv.org/abs/2405.11868; local PDF: `pdfs/2405.11868.pdf` |
| 33 | GCL-JAM, Yang et al., 2025 | AAAI 2025 | Joint spectral augmentation of attributes and topology. | Models attribute-topology correlation instead of perturbing them separately. | Strong recent method for robust spectral augmentation. | AAAI: https://ojs.aaai.org/index.php/AAAI/article/view/35506; local PDF: `pdfs/yang2025_gcl_jam.pdf` |
| 34 | Improving GCL with Community Structure (IGCL-CS), Chen et al., 2025 | UAI 2025 | Community-structure contrast to reduce exhaustive node-pair contrast. | Improves efficiency by contrasting with communities rather than all node pairs. | Useful when scalability/efficiency is a claim. | OpenReview: https://openreview.net/forum?id=y5v96C3z47 |
| 35 | Uncertainty-guided GCL from a Unified Perspective (UGCL), Li et al., 2025 | IJCAI 2025 | Sample uncertainty guides multi-scale augmentation and weighted contrastive loss. | Targets ambiguous samples and representation quality. | Good recent augmentation-weighting baseline. | IJCAI: https://www.ijcai.org/proceedings/2025/629 |
| 36 | Universal Graph Self-Contrastive Learning (GRASS), Yang et al., 2025 | IJCAI 2025 | Augmentation-free self-contrast from included/non-included attributes. | Designed for both homophilic and heterophilic node classification. | Direct competitor for universal node-level GCL. | IJCAI: https://www.ijcai.org/proceedings/2025/393 |
| 37 | Beyond Homophily: GCL with Macro-Micro Message Passing (M3P-GCL), Chen et al., 2025 | AAAI 2025 | Macro/micro message passing for heterophily-aware contrastive learning. | Addresses homophily-limited encoders and mixed structural signals. | Relevant to heterophilic benchmarks. | AAAI PDF: https://ojs.aaai.org/index.php/AAAI/article/view/33751 |
| 38 | Why Does Dropping Edges Usually Outperform Adding Edges in GCL? (EPAGCL), Xu et al., 2025 | AAAI 2025 | Error Passing Rate explains edge dropping vs adding; uses both operations adaptively. | Gives theory and algorithm for stable edge augmentation. | Good augmentation-theory and edge-policy reference. | AAAI: https://ojs.aaai.org/index.php/AAAI/article/view/35488; arXiv: https://arxiv.org/abs/2412.08128 |
| 39 | Khan-GCL, Wang et al., 2025 | arXiv preprint | KAN encoder plus semantically meaningful hard negatives. | Claims strong results across biochemical and social graph datasets. | Recent hard-negative branch; useful but needs independent validation. | arXiv: https://arxiv.org/abs/2505.15103; local PDF: `pdfs/2505.15103.pdf` |

## Theme Grouping

| Theme | Representative Papers | Core Takeaway |
|---|---|---|
| Mutual-information and multi-view foundations | DGI, GMI, MVGRL, GCC | Before “GCL” became the standard label, graph SSL already used MI and subgraph discrimination to extract node/graph structure without labels. |
| Augmentation-centric GCL | GraphCL, GRACE/GCA, JOAO, AD-GCL, PyGCL, InfoGCL | View construction is the central design axis; adaptive, automated, adversarial, and information-aware strategies all try to avoid semantic damage. |
| Negative-free / decorrelation / simplified SSL | BGRL, CCA-SSG, Graph Barlow Twins, SUGRL | Strong results often do not require large negative sets; simpler objectives can be more scalable and stable. |
| Generative graph SSL as competitor | GraphMAE, GraphMAE2 | Masked autoencoding is a serious alternative to contrastive objectives and should be included in baselines. |
| Heterophily and spectral GCL | AF-GCL, HLCL, PolyGCL, ROSEN, GCL-JAM, GRASS, M3P-GCL | Modern GCL must handle high-frequency / heterophilic signals instead of assuming homophily-biased positives. |
| Application-specific GCL | XSimGCL, LightGCL, CM-GCL, GAugLLM | Recommendation, imbalanced node classification, and text-attributed graphs need domain-specific view design. |
| Loss, robustness, and theory | GLATE, adversarial robustness study, EPAGCL, IGCL-CS, UGCL, Khan-GCL | Recent work shifts from inventing augmentations to understanding temperature, false positives/negatives, stability, hard negatives, and computational cost. |

## Consensus

- View quality matters more than simply adding stronger perturbations. A “harder” augmentation can be harmful when it breaks semantics.
- Classic GCL is biased toward homophily and low-frequency smoothness; heterophilic graphs need high-frequency or mixed-frequency mechanisms.
- Negative samples are not universally necessary. BGRL, CCA-SSG, Graph Barlow Twins, and SUGRL show that alignment/decorrelation/simple structural objectives can be competitive.
- Downstream task granularity matters: node-level, graph-level, edge-level, recommendation, and text-attributed graph settings should not share the same evaluation assumptions.
- Newer papers increasingly optimize reliability and efficiency: community-level contrast, uncertainty-weighted contrast, adaptive edge adding/dropping, and LLM-guided semantic views.

## Gaps and Opportunities

1. Node-wise spectral adaptation: Most spectral GCL methods still learn global or coarse filters; mixed local homophily suggests node-conditioned low/high-frequency fusion.
2. Semantic-preservation metrics: Many papers infer semantic preservation from accuracy, but few directly measure whether augmentation preserves label-relevant semantics.
3. False-negative control: Hard-negative methods can improve discrimination but risk pushing semantically similar nodes/graphs apart.
4. LLM augmentation safety: GAugLLM-style methods need controls for prompt instability, label leakage, and semantic drift.
5. Reproducible heterophily evaluation: Papers differ in splits, backbones, homophily metrics, and linear evaluator settings; fair comparison requires strict protocol matching.
6. Cross-domain stress testing: Most claims are benchmark-centered; robustness to distribution shift, noisy graphs, and missing attributes is still thin.

## Recommended Reading Order

1. Foundations: DGI, MVGRL, GraphCL, GCA, PyGCL.
2. Practical baselines: BGRL, CCA-SSG, SUGRL, GraphMAE/GraphMAE2.
3. Heterophily/spectral core: AF-GCL, HLCL, PolyGCL, ROSEN, GCL-JAM, GRASS, M3P-GCL.
4. Recent augmentation theory: EPAGCL, UGCL, IGCL-CS, GLATE.
5. Application branches: GAugLLM for text-attributed graphs; XSimGCL/LightGCL for recommendation; CM-GCL for imbalance/multimodal nodes.

## Limitations

- Semantic Scholar was rate-limited, so citation counts and some venue metadata were not refreshed from S2 in this run.
- Several OpenReview/ICLR-submission entries are useful idea sources but should not be cited as peer-reviewed baselines unless their final publication status is independently checked.
- Only the 15 local PDFs were text-inspected directly; the remaining papers were summarized from arXiv/OpenReview/venue pages and abstracts.
