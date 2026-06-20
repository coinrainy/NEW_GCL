---
type: paper
node_id: paper:hou2023_graphmae2_decodingenhanced_masked
title: "GraphMAE2: A Decoding-Enhanced Masked Self-Supervised Graph Learner"
authors: ["Zhenyu Hou", "Xiao Liu", "Yukuo Cen", "Yuxiao Dong", "Hongxia Yang", "Chunjie Wang", "Jie Tang"]
year: 2023
venue: "WWW 2023"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["graph-ssl", "generative", "masked-autoencoder", "baseline"]
added: 2026-06-17T17:04:44Z
---

# GraphMAE2: A Decoding-Enhanced Masked Self-Supervised Graph Learner

## One-line thesis
Strengthens masked graph autoencoding with decoding enhancements and compares against contrastive SSL baselines.

## Problem / Gap
Masked graph autoencoders can be vulnerable when input features are noisy or insufficiently discriminative. The paper targets the weakness that plain masked feature reconstruction may rely too directly on disturbed feature targets.

## Method
GraphMAE2 regularizes masked feature reconstruction through decoding enhancements. Multi-view random re-mask decoding injects randomness into reconstruction in feature space, while latent representation prediction enforces reconstruction in embedding space. The goal is to make masked graph SSL less dependent on brittle raw-feature reconstruction targets.

## Key Results
- Reported to achieve top results across various public datasets.
- Reports at least 2.45% improvement over state-of-the-art baselines on ogbn-Papers100M with 111M nodes and 1.6B edges.
- Demonstrates scalability on very large graph data according to the abstract.

## Assumptions
- Masked reconstruction remains useful if the decoder target is regularized.
- Feature-space and latent-space reconstruction provide complementary supervision.
- Large-scale graph benchmarks are appropriate for testing decoding-enhanced graph SSL.

## Limitations / Failure Modes
- Still depends on masked feature reconstruction as the core pretext task.
- Added decoding mechanisms introduce extra design choices beyond GraphMAE.
- The available source does not state behavior under heterophily-specific splits or noisy topology.

## Reusable Ingredients
- Multi-view random re-mask decoding as a robustness improvement over plain masking.
- Latent representation prediction as a second reconstruction target.
- Large-scale ogbn-Papers100M evaluation as a scalability reference.

## Open Questions
- Which gains come from better decoding rather than larger model capacity or training budget?
- Can latent reconstruction help feature-poor heterophilic graphs where raw reconstruction is weak?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
GraphMAE2 strengthens the masked-autoencoder baseline; any new SSL method should include GraphMAE/GraphMAE2-style controls before claiming a positive method improvement.
