---
type: paper
node_id: paper:liu2024_reinforcement_graph_augmentation
title: "Graph Contrastive Learning with Reinforcement Augmentation"
authors: ["Ziyang Liu", "Chaokun Wang", "Cheng Wu"]
year: 2024
venue: "IJCAI"
external_ids:
  arxiv: null
  doi: "10.24963/ijcai.2024/246"
  s2: null
tags: ["gcl", "augmentation", "reinforcement-learning", "view-generator"]
added: 2026-06-18T00:00:00Z
---

# Graph Contrastive Learning with Reinforcement Augmentation

## One-line thesis
Treat graph data augmentation as a reinforcement learning process so the view learner progressively adjusts edge weights instead of using frozen random perturbation parameters.

## Reusable Ingredients
- Model augmentation as an MDP.
- Use an actor-critic view learner to update edge weights continuously.
- Reward views that reduce redundancy while preserving graph information.

## Relevance to This Project
Useful if fixed edge drop/add rates are brittle, but it is a higher-complexity experiment than UGCL/EPAGCL/AUGCL.

## Source
https://www.ijcai.org/proceedings/2024/0246.pdf

