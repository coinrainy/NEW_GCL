---
type: topic
node_id: topic:gcl_node_classification_improvement
title: "GCL Node Classification Improvement Candidates"
created: 2026-06-18
paper_count: 34
status: active
---

# GCL Node Classification Improvement Candidates

## Scope

This topic collects papers that are likely to improve graph contrastive learning node-classification experiments. It is more implementation-oriented than `topic:graph_contrastive_learning`: each paper is connected to a concrete experimental knob such as augmentation policy, loss weighting, hard negative mining, heterophily-aware filtering, augmentation-free contrast, or class-imbalance handling.

## Best First Experiments

| Experiment | Papers | Why |
|---|---|---|
| Uncertainty-weighted augmentation/loss | UGCL, AUGCL | Low code disruption; directly targets poor positives/negatives and noisy view strength. |
| Edge policy replacement | EPAGCL, EDA-GCL, GCL-JAM | Local benchmark suggests recent gains often come from better edge/view construction. |
| Heterophily branch | M3P-GCL, GRASS, PolyGCL, HLCL, Less is More | Necessary for Actor/Chameleon/Squirrel/WebKB where homophily-biased GCL fails. |
| Degree/hard-node weighting | SHARP/HAR, NML-GCL | Attacks degree bias and false negatives in InfoNCE-like objectives. |
| Augmentation-free control | GRASS, AF-GCL, AFECL, Graph Barlow Twins | Tells whether perturbation is helping or harming. |
| Setting-specific branch | ImGCL, CM-GCL, SAGCL, GAugLLM | Use only when the dataset setting matches imbalance, multimodality, or TAG features. |

## Shortlist

See `literature/gcl-node-classification-improvement-candidates.md` for the full 34-paper table and experiment recipes.

## Gaps

- Node-wise local homophily, uncertainty, and degree bias are usually handled separately; combining them may improve both homophilic and heterophilic datasets.
- Recent strong papers use inconsistent evaluators, label budgets, and feature preprocessing; a fair implementation should lock the splitter, probe, and features first.
- Augmentation-free methods are valuable controls because many GCL gains may come from avoiding harmful perturbations rather than from better contrastive learning itself.
- TAG/LLM papers can improve reported node classification but are not comparable to raw-feature GCL unless all baselines share the same semantic features.

