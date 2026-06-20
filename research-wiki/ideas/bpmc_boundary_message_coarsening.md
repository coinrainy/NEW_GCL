---
type: idea
node_id: idea:bpmc_boundary_message_coarsening
title: "Boundary-Preserving Message Coarsening for Node Classification"
stage: gate0_candidate
outcome: pending
created: 2026-06-21
updated: 2026-06-21
reviewer_source: multi_agent_v1.spawn_agent
review_agent_id: 019ee62b-b73a-7e00-ba7a-dca95ceaeac7
---

# Boundary-Preserving Message Coarsening for Node Classification

## Hypothesis

Node classification needs a bounded local evidence set: compress redundant homophilic messages into consensus prototypes while preserving high-discrepancy boundary messages that ordinary aggregation would erase.

## Status

Weak Go / strict Gate0-only. No pilot has been run yet.

## Based On

- CV token merging/pruning
- Tokenphormer / tokenized graph Transformer boundary as prior collision
- Local failures of ACR-GCL, GateMix, GSC, RawSafe TRAIL, ProbeSketch

## Gate

Proceed only to cheap Gate0. Stop if direct controls, full attention, random merge, or no-boundary ablation match BPMC.
