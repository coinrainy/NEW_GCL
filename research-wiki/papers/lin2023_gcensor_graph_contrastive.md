---
type: paper
node_id: paper:lin2023_gcensor_graph_contrastive
title: "G-Censor: Graph Contrastive Learning with Task-Oriented Counterfactual Views"
authors: ["Tianqianjin Lin", "Yangyang Kang", "Zhuoren Jiang", "Xurui Li", "Changlong Sun", "Cui Huang", "Xiaozhong Liu"]
year: 2023
venue: "ICLR 2023 submission"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["gcl", "counterfactual", "task-aware", "unverified-status"]
added: 2026-06-17T17:04:42Z
---

# G-Censor: Graph Contrastive Learning with Task-Oriented Counterfactual Views

## One-line thesis
Constructs task-oriented counterfactual positive and negative views for node property prediction.

## Problem / Gap
Many GCL augmentations are task-agnostic and may create views that do not help the downstream node property prediction task. The paper targets task-oriented counterfactual views for more useful positives and negatives.

## Method
G-CENSOR generates task-oriented counterfactual positive and negative views for raw ego-graphs. It jointly learns to produce these counterfactual views and train GNNs with a contrastive objective between raw ego-graphs and their counterfactual counterparts. The method is designed for node property prediction rather than generic graph perturbation.

## Key Results
- Experiments on eight real-world datasets report consistent gains over existing state-of-the-art GCL methods.
- The source states improved task performance and generalizability for a series of typical GNNs.
- Exact numeric improvements are not stated in the available source snippet.

## Assumptions
- Task-oriented counterfactuals can be generated without corrupting label-relevant semantics.
- Ego-graph views contain enough local information for node property prediction.
- Counterfactual positives and negatives are more informative than random augmentations.

## Limitations / Failure Modes
- Task-oriented view generation may depend on supervision or task signals that limit pure SSL use.
- Counterfactual generation can introduce false positives or false negatives if the task signal is noisy.
- The venue/status in the page is marked as an ICLR 2023 submission, so results should be checked before treating as archival.

## Reusable Ingredients
- Counterfactual positive and negative view construction.
- Ego-graph-level contrast for node property prediction.
- Generalizability testing across multiple GNN backbones.

## Open Questions
- How can task-oriented counterfactuals be generated without hidden label leakage?
- Do counterfactual views still help under heterophily where local ego-graphs mix classes?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Relevant to semantic-preserving and hard-negative GCL, but the project should treat it as a prior to control against rather than a direction unless counterfactual gains pass strict baselines.
