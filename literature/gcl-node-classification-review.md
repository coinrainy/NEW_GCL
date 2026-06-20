---
topic: "Graph Contrastive Learning for Node Classification"
aliases: ["GCL node classification", "图对比学习节点分类"]
created: "2026-06-18"
sources_used: ["local-benchmark", "local-wiki", "arxiv", "openreview", "web"]
benchmark_note: "../benchmark/gcl_node_classification_2025_2026_random10_10_80_and_geomgcn.md"
wiki_topic: "../research-wiki/topics/graph-contrastive-learning.md"
---

# Graph Contrastive Learning for Node Classification

## Scope

This note continues the GCL literature review with a narrower question: which graph contrastive learning papers are suitable for node-classification experiments. The key distinction is whether a paper reports node classification under comparable protocols, especially `random 10/10/80` for common homophilic graphs and `Geom-GCN 48/32/20` for heterophilic graphs.

Do not mix raw-feature GCL, text-attributed graph methods with LLM features, imbalanced-node settings, and few-shot settings in one ranking table unless the input features, labels, and evaluator are explicitly aligned.

## Direct Comparison Set

| Paper / Method | Venue / Status | Problem | Method | Node-classification relevance | Source |
|---|---|---|---|---|---|
| DGI | ICLR 2019 | Unsupervised node representation learning. | Local-global mutual information maximization. | Historical baseline for citation-style node classification. | OpenReview: https://openreview.net/forum?id=rklz9iAcKQ |
| MVGRL | ICML 2020 | Multi-view graph representation learning. | Contrasts adjacency/neighborhood and diffusion views. | Classic node/graph classification baseline; useful for linear evaluation setup. | arXiv: https://arxiv.org/abs/2006.05582 |
| GCA | WWW 2021 | Random augmentation may destroy important structure. | Adaptive centrality-aware topology and feature augmentation. | Strong classic node-level GCL baseline on Cora/CiteSeer/PubMed style splits. | arXiv: https://arxiv.org/abs/2010.14945 |
| BGRL | ICLR 2022 | Negative sampling and memory cost hurt scaling. | Bootstrap/EMA target encoder without negatives. | Scalable negative-free baseline for large node-classification graphs. | OpenReview: https://openreview.net/forum?id=0UXT6PpRpW |
| PyGCL empirical study | NeurIPS Datasets and Benchmarks 2021 | GCL design space lacks controlled evaluation. | Studies augmentation, contrast mode, objective, and negative mining. | Use as protocol and implementation reference. | OpenReview: https://openreview.net/forum?id=UuUbIYnHKO |
| AF-GCL | arXiv 2022 | Augmentations can suppress high-frequency signals. | Augmentation-free GCL with spectral analysis. | Mechanistic baseline for heterophily discussion. | arXiv: https://arxiv.org/abs/2204.04874 |
| PolyGCL | ICLR 2024 Spotlight | Fixed low-pass assumptions fail under heterophily. | Learnable spectral polynomial filters build low-/high-pass views. | Important spectral GCL baseline for homophilic and heterophilic datasets. | OpenReview: https://openreview.net/forum?id=y21ZO6M86t |
| ROSEN | WWW 2024 | Positive-pair reliability is fragile in heterophilic graphs. | Local block-diagonal structure inference for reliable positives. | Strong heterophily-aware positive sampling baseline. | OpenReview: https://openreview.net/forum?id=MsQd9Gi33L |
| IGCL-CS | UAI 2025 | Pairwise contrast is expensive and may ignore community structure. | Community-structure contrast reduces node-pair complexity. | Direct 2025 baseline; useful when efficiency is part of the claim. | OpenReview: https://openreview.net/forum?id=y5v96C3z47 |
| UGCL | IJCAI 2025 | Augmentation and objective are often optimized independently. | Sample uncertainty guides multi-scale augmentation and weighted contrastive loss. | Direct 2025 node-classification baseline in the local benchmark. | IJCAI: https://www.ijcai.org/proceedings/2025/629 |
| GRASS | IJCAI 2025 | Augmentation and positive/negative selection limit universality. | Node-attribute self-contrast without explicit graph augmentation. | Direct 2025 baseline across homophilic and heterophilic graphs. | IJCAI: https://www.ijcai.org/proceedings/2025/393 |
| M3P-GCL | AAAI 2025 | Homophily-limited message passing weakens GCL on non-homophilous graphs. | Macro and micro message passing with structural/attribute views and adaptive self-propagation. | Direct heterophily baseline for Geom-GCN split. | AAAI: https://ojs.aaai.org/index.php/AAAI/article/view/33751 |
| GCL-JAM | AAAI 2025 | Attribute and topology augmentations are often decoupled. | Joint spectral augmentation of attributes and topology. | Direct 2025 baseline for both homophilic and heterophilic splits. | AAAI: https://ojs.aaai.org/index.php/AAAI/article/view/35506 |
| NML-GCL | IJCAI 2025 / arXiv | False negatives degrade InfoNCE-style GCL. | Learns a negative metric network with bi-level optimization. | Direct but narrower benchmark coverage in the local table. | IJCAI: https://www.ijcai.org/proceedings/2025/794; arXiv: https://arxiv.org/abs/2505.10307 |
| EPAGCL | AAAI 2025 / arXiv | Edge dropping often beats edge adding, but why is unclear. | Error Passing Rate guides edge dropping and adding. | Direct homophilic node-classification baseline; report variants separately. | arXiv: https://arxiv.org/abs/2412.08128 |
| EDA-GCL | AAAI 2026 | Existing adversarial augmentation misses intra-view neighborhood inconsistency. | Edge self-adversarial augmentation learns pairwise adversarial views. | Direct 2026 baseline, especially for low-homophily/noisy graphs. | AAAI: https://ojs.aaai.org/index.php/AAAI/article/view/39085 |
| SAGCL | AAAI 2026 | LLM node semantics may misalign with GNN propagation on text-attributed graphs. | Node-oriented mixture of experts plus stage-aware contrast. | Direct only for TAG/LLM feature settings. | AAAI: https://ojs.aaai.org/index.php/AAAI/article/view/38695 |

## Conditional Related Work

| Paper / Method | Setting | Use |
|---|---|---|
| HLCL | Heterophily-aware GCL via graph filters. | Cite for low-/high-pass view construction before PolyGCL/GCL-JAM. |
| ImGCL | Imbalanced node classification. | Include only when evaluating class imbalance. |
| CM-GCL | Co-modality GCL for imbalanced node classification. | Relevant for text-rich or multimodal imbalanced graphs. |
| G-Censor | Counterfactual views for node property prediction. | Useful for task-oriented augmentation discussion. |
| Supervised/few-shot GCL | Few-shot node classification. | Keep separate from self-supervised transductive node classification. |
| DoG | Diffusion-generated graph structure for node-level learning and GCL. | Related augmentation/generation direction, not a standard GCL baseline. |
| RASH | Contrastive learning for heterogeneous graphs with homophily/heterophily separation. | Include only if heterogeneous graphs are in scope. |

## Comparison Protocol Advice

1. For homophilic transductive node classification, prioritize `random 10/10/80`: Cora, CiteSeer, PubMed, Amazon-Photo, Amazon-Computers, Coauthor-CS, Coauthor-Physics, Wiki-CS, and DBLP.
2. For heterophilic node classification, prioritize `Geom-GCN 48/32/20`: Actor, Chameleon, Squirrel, Cornell, Texas, and Wisconsin.
3. Treat linear probing, logistic regression, end-to-end fine-tuning, and LLM-derived node features as different evaluation regimes.
4. Report method variants separately when the paper reports them separately, especially EPAGCL/EPAGCL*.
5. Avoid ranking TAG/LLM methods such as SAGCL against raw-feature GCL unless all compared methods receive the same text encoder features.

## Emerging Themes

The direct node-classification branch has moved from generic graph augmentation toward view reliability and setting awareness. GCA and PyGCL made augmentation policy and evaluation protocol visible. AF-GCL, PolyGCL, ROSEN, M3P-GCL, GCL-JAM, and EDA-GCL shift attention to heterophily, spectral behavior, local neighborhood inconsistency, and reliable positives. UGCL, NML-GCL, and GRASS attack a different weakness: the contrastive objective itself, especially uncertainty, false negatives, and whether explicit graph augmentation is needed.

The most useful related-work narrative is therefore not chronological alone. A stronger structure is: classic graph SSL baselines, augmentation-aware GCL, heterophily/spectral GCL, negative/positive-pair reliability, and setting-specific extensions such as imbalanced, few-shot, and TAG/LLM node classification.

## Open Gaps For New Work

- Node-wise local homophily estimation is still underused in GCL view construction.
- Fairness under fixed splits is fragile because recent papers differ in evaluator, feature preprocessing, and label usage.
- False negatives remain a problem when graph topology, attributes, and labels disagree.
- Heterophily-aware GCL often focuses on benchmark accuracy but less on calibration, robustness, or semantic preservation.
- TAG/LLM GCL introduces a new leakage and comparability problem: the text encoder can contribute task knowledge that classic raw-feature baselines never receive.
