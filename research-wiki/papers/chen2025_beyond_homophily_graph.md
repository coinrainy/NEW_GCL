---
type: paper
node_id: paper:chen2025_beyond_homophily_graph
title: "Beyond Homophily: Graph Contrastive Learning with Macro-Micro Message Passing"
authors: ["Yiyuan Chen", "Donghai Guan", "Weiwei Yuan", "Tianzi Zang"]
year: 2025
venue: "AAAI 2025"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["gcl", "heterophily", "message-passing", "aaai"]
added: 2026-06-17T17:04:45Z
---

# Beyond Homophily: Graph Contrastive Learning with Macro-Micro Message Passing

## One-line thesis
Uses macro/micro message passing to improve GCL on heterophilic graphs.

## Problem / Gap
Many GCL methods are tuned around homophilous message passing and can lose useful information on non-homophilous graphs. The paper targets a GCL design that works across both homophilous and non-homophilous settings.

## Method
M3P-GCL uses Macro and Micro Message Passing inside a graph contrastive learning framework. The macro/micro split is intended to capture complementary levels of graph information rather than relying on a single neighborhood aggregation pattern. It is framed as a way to move GCL beyond homophily-biased message passing.

## Key Results
- The available primary source states that M3P-GCL advances performance on both homophilous and non-homophilous graphs.
- Exact benchmark numbers are not stated in the available source snippet.

## Assumptions
- Homophilous and non-homophilous graphs require different message-passing scales or granularities.
- Macro-level and micro-level signals are complementary rather than redundant.
- Node representation learning benefits from explicit multi-granularity contrastive structure.

## Limitations / Failure Modes
- The available source snippet does not specify which graph regimes still fail.
- Macro/micro message passing may add architectural complexity relative to simple spectral or feature baselines.
- The method may be sensitive to how macro structures are constructed.

## Reusable Ingredients
- Macro/micro decomposition as a candidate design axis for heterophily-aware GCL.
- Evaluation split between homophilous and non-homophilous graphs.
- A baseline family for ideas that claim local/global message-passing improvements.

## Open Questions
- How should a model decide whether a node needs macro or micro information?
- Can macro/micro routing beat simpler per-node spectral or reliability gates?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Relevant to GCL-GAP-002 and the search for positive heterophily-aware GCL ideas. It cautions that new message-passing methods need strong controls against existing macro/micro designs.
