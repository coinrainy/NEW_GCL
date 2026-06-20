---
type: paper
node_id: paper:ji2025_osgcl_oneshot_learner
title: "OS-GCL: A One-Shot Learner in Graph Contrastive Learning"
authors: ["Cheng Ji", "Chenrui He", "Qian Li", "Qingyun Sun", "Xingcheng Fu", "Jianxin Li"]
year: 2025
venue: "IJCAI"
external_ids:
  arxiv: null
  doi: "10.24963/ijcai.2025/330"
  s2: null
tags: ["gcl", "node-classification", "objective", "probabilistic-contrast"]
added: 2026-06-18T00:00:00Z
---

# OS-GCL: A One-Shot Learner in Graph Contrastive Learning

## One-line thesis
InfoNCE-style node-level GCL behaves like a massive one-shot classifier; estimating feature/topology distributions and using ProbNCE can strengthen weak self-supervised signals.

## Reusable Ingredients
- Replace deterministic node embeddings with distributional features.
- Estimate topology probability and propagate feature probability over topology probability.
- Use distribution contrast instead of only point-vector contrast.

## Relevance to This Project
Useful as a higher-risk objective replacement if simple uncertainty weighting is not enough.

## Source
https://www.ijcai.org/proceedings/2025/0330.pdf

