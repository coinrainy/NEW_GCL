---
type: paper
node_id: paper:bielak2021_graph_barlow_twins
title: "Graph Barlow Twins: A self-supervised representation learning framework for graphs"
authors: ["Piotr Bielak", "Tomasz Kajdanowicz", "Nitesh V. Chawla"]
year: 2021
venue: "Knowledge-Based Systems, Volume 256, 28 November 2022, 109631"
external_ids:
  arxiv: "2106.02466"
  doi: null
  s2: null
tags: ["gcl", "negative-free", "redundancy-reduction"]
added: 2026-06-17T17:04:39Z
---

# Graph Barlow Twins: A self-supervised representation learning framework for graphs

## One-line thesis
Adapts Barlow Twins redundancy reduction to self-supervised graph representation learning.

## Problem / Gap
Most graph SSL methods inherited contrastive losses that require negative samples, but defining reliable negatives on graphs is difficult. The paper targets negative-free graph representation learning without relying on asymmetric architectures.

## Method
Graph Barlow Twins applies a Barlow Twins-style cross-correlation loss to graph representations. Two augmented graph views are encoded, and the objective pushes corresponding embedding dimensions to agree while reducing redundancy across dimensions. The method avoids explicit negative pairs and avoids the non-symmetric online/target architecture used by BGRL.

## Key Results
- Competitive with the best self-supervised graph methods and fully supervised baselines in the reported evaluation.
- About 30 times faster than BGRL according to the abstract.
- Requires fewer hyperparameters than the compared negative-free BGRL-style alternative.

## Assumptions
- Two graph views can be generated without destroying task-relevant semantics.
- Redundancy reduction across embedding dimensions is enough to prevent collapse without negative samples.
- Standard graph SSL benchmarks reflect the negative-sampling difficulty the method targets.

## Limitations / Failure Modes
- The abstract does not specify behavior under heterophily, noisy topology, or distribution shift.
- The method still depends on meaningful graph augmentations even though it removes negative sampling.
- Detailed dataset-level failure cases are not stated in source.

## Reusable Ingredients
- Cross-correlation redundancy reduction as a negative-free GCL objective.
- A simple baseline for testing whether negative mining is actually needed in a new graph SSL idea.
- Runtime and hyperparameter-count comparisons against BGRL-style asymmetric methods.

## Open Questions
- When do graph augmentations plus redundancy reduction fail compared with explicit hard-negative objectives?
- Does negative-free redundancy reduction remain reliable on heterophilic or noisy node-classification graphs?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Useful as a strong simplicity and efficiency baseline for positive GCL method ideation: a new method should beat or clearly complement negative-free redundancy reduction, not just add machinery.

## Abstract (original)

> The self-supervised learning (SSL) paradigm is an essential exploration area, which tries to eliminate the need for expensive data labeling. Despite the great success of SSL methods in computer vision and natural language processing, most of them employ contrastive learning objectives that require negative samples, which are hard to define. This becomes even more challenging in the case of graphs and is a bottleneck for achieving robust representations. To overcome such limitations, we propose a framework for self-supervised graph representation learning - Graph Barlow Twins, which utilizes a cross-correlation-based loss function instead of negative samples. Moreover, it does not rely on non-symmetric neural network architectures - in contrast to state-of-the-art self-supervised graph representation learning method BGRL. We show that our method achieves as competitive results as the best self-supervised methods and fully supervised ones while requiring fewer hyperparameters and substantially shorter computation time (ca. 30 times faster than BGRL).
