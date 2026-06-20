---
type: paper
node_id: paper:micheli2023_addressing_heterophily_node
title: "Addressing Heterophily in Node Classification with Graph Echo State Networks"
authors: ["Alessio Micheli", "Domenico Tortorella"]
year: 2023
venue: "Neurocomputing, vol. 550, article 126506 (2023)"
external_ids:
  arxiv: "2305.08233"
  doi: null
  s2: null
tags: ["gcl", "node-classification", "heterophily", "spectral"]
added: 2026-06-17T17:13:21Z
---

# Addressing Heterophily in Node Classification with Graph Echo State Networks

## One-line thesis
Generalized eigenvalue-based spectral networks provide a heterophily-capable backbone idea for GCL encoders.

## Problem / Gap
Standard message-passing GNNs work well on homophilous graphs but can fail when same-class nodes are far apart. Existing fixes often rely on architectural tweaks or rewiring to reduce oversmoothing or improve long-range propagation.

## Method
The paper uses Graph Echo State Network (GESN), a reservoir computing model for graphs. Node embeddings are recursively computed by an untrained message-passing function rather than a fully trained deep architecture. The analysis connects iterations of the recursive embedding function with shortest-path distributions.

## Key Results
- GESN achieves better or comparable accuracy than most fully trained deep heterophily models in the reported experiments.
- The paper reports an improved efficiency/accuracy trade-off.
- Analysis shows correlation between recursive embedding iterations and shortest-path distributions.

## Assumptions
- Recursive untrained message passing can encode useful structural relationships.
- Heterophily can be handled by capturing longer-range structural patterns rather than only close-neighbor smoothing.
- Efficiency/accuracy trade-off matters alongside raw accuracy.

## Limitations / Failure Modes
- This is a node-classification backbone paper, not a GCL method.
- Reservoir hyperparameters and recursion depth may be sensitive to graph structure.
- The abstract does not state whether the approach improves self-supervised pretraining.

## Reusable Ingredients
- Reservoir-style untrained message passing as a heterophily-capable encoder control.
- Shortest-path distribution analysis for interpreting propagation depth.
- Efficiency/accuracy trade-off as a reporting dimension.

## Open Questions
- Can reservoir-style encoders serve as strong frozen backbones for GCL?
- Which heterophily gains come from architecture alone rather than self-supervised objectives?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Useful as a heterophily backbone control. New GCL methods on heterophilic graphs should separate encoder effects from pretraining-objective effects.

## Abstract (original)

> Node classification tasks on graphs are addressed via fully-trained deep message-passing models that learn a hierarchy of node representations via multiple aggregations of a node's neighbourhood. While effective on graphs that exhibit a high ratio of intra-class edges, this approach poses challenges in the opposite case, i.e. heterophily, where nodes belonging to the same class are usually further apart. In graphs with a high degree of heterophily, the smoothed representations based on close neighbours computed by convolutional models are no longer effective. So far, architectural variations in message-passing models to reduce excessive smoothing or rewiring the input graph to improve longer-range message passing have been proposed. In this paper, we address the challenges of heterophilic graphs with Graph Echo State Network (GESN) for node classification. GESN is a reservoir computing model for graphs, where node embeddings are recursively computed by an untrained message-passing function. Our experiments show that reservoir models are able to achieve better or comparable accuracy with respect to most fully trained deep models that implement ad hoc variations in the architectural bias or perform rewiring as a preprocessing step on the input graph, with an improvement in terms of efficiency/accuracy trade-off. Furthermore, our analysis shows that GESN is able to effectively encode the structural relationships of a graph node, by showing a correlation between iterations of the recursive embedding function and the distribution of shortest paths in a graph.
