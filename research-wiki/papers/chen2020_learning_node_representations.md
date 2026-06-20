---
type: paper
node_id: paper:chen2020_learning_node_representations
title: "Learning Node Representations against Perturbations"
authors: ["Xu Chen", "Yuangang Pan", "Ivor Tsang", "Ya Zhang"]
year: 2020
venue: "arXiv"
external_ids:
  arxiv: "2008.11416"
  doi: null
  s2: null
tags: ["node-classification", "robustness", "perturbation", "contrastive"]
added: 2026-06-17T17:13:13Z
---

# Learning Node Representations against Perturbations

## One-line thesis
Learns node representations robust to perturbations with a stability-identifiability contrastive objective.

## Problem / Gap
GNN representations benefit from smoothness, but many models are fragile to small perturbations in graph inputs. The paper targets reliable node representations that stay stable under slight perturbation while remaining identifiable across different structures.

## Method
SIGNNAP formalizes stability and identifiability with a contrastive objective. It preserves conventional GNN smoothness by wrapping existing backbones such as GCN, GraphSAGE, and GAT. The framework is unsupervised and is designed to learn node embeddings that resist perturbation without changing the backbone family.

## Key Results
- Evaluated on six benchmarks under both transductive and inductive node-classification setups.
- The abstract reports effectiveness of SIGNNAP across those settings.
- Exact accuracy or robustness deltas are not stated in source.

## Assumptions
- Slight input perturbations should not change the semantic identity of a node representation.
- Different graph structures should remain distinguishable in embedding space.
- Standard smoothness-biased GNN backbones are acceptable if augmented with stability-identifiability training.

## Limitations / Failure Modes
- The abstract does not specify robustness against adaptive attacks or severe topology corruption.
- The method may inherit homophily/smoothness bias from the chosen GNN backbone.
- Failure behavior on heterophilic graphs is not stated in source.

## Reusable Ingredients
- Stability-identifiability as a two-part robustness criterion for graph SSL.
- Backbone-agnostic contrastive wrapper around GCN, GraphSAGE, or GAT.
- Transductive plus inductive evaluation as a robustness sanity check.

## Open Questions
- How much perturbation can be tolerated before stability conflicts with class separability?
- Does the stability-identifiability objective help when the graph is heterophilic rather than merely noisy?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Useful for robustness-oriented positive ideas, especially if a new GCL method claims semantic stability under noisy topology. It should still be tested against strong direct baselines under the project’s accuracy-first stop rule.

## Abstract (original)

> Recent graph neural networks (GNN) has achieved remarkable performance in node representation learning. One key factor of GNN's success is the \emph{smoothness} property on node representations. Despite this, most GNN models are fragile to the perturbations on graph inputs and could learn unreliable node representations. In this paper, we study how to learn node representations against perturbations in GNN. Specifically, we consider that a node representation should remain stable under slight perturbations on the input, and node representations from different structures should be identifiable, which two are termed as the \emph{stability} and \emph{identifiability} on node representations, respectively. To this end, we propose a novel model called Stability-Identifiability GNN Against Perturbations (SIGNNAP) that learns reliable node representations in an unsupervised manner. SIGNNAP formalizes the \emph{stability} and \emph{identifiability} by a contrastive objective and preserves the \emph{smoothness} with existing GNN backbones. The proposed method is a generic framework that can be equipped with many other backbone models (e.g. GCN, GraphSage and GAT). Extensive experiments on six benchmarks under both transductive and inductive learning setups of node classification demonstrate the effectiveness of our method. Codes and data are available online:~\url{https://github.com/xuChenSJTU/SIGNNAP-master-online}
