# BPMC Experiment Code Review

**Date**: 2026-06-21  
**Reviewer**: Codex sub-agent `019ee645-64c8-7883-ade0-350d103da144`  
**Claude MCP**: not used

## Blocking Issues Found

- `bpmc_full` originally selected duplicate edges as both consensus and boundary.
- PubMed path originally pointed at a nested Planetoid directory and could trigger download.
- M1 split0 smoke could be misreported as formal `Gate0-PASS`.
- M0 miss could auto-continue to M1.
- Resume could reuse stale results after code changes.

## Fixes Applied

- Full BPMC selection is disjoint and records `duplicate_selected_edges`.
- PubMed root was fixed; `data_sanity pubmed` passed.
- Result JSON records `code_hash`; runner records `runner_code_hash`; resume requires command/hash/clean-result match.
- M0-GATE-MISS no longer auto-continues to M1.
- M1 smoke positive is not formal pass; formal `Gate0-PASS` requires at least 3 seeds and PubMed in the dataset set.
- Smoke-positive next command includes `--include_pubmed --seeds 0,1,2`.
- Rescue records a predeclared expected outcome.
- Message-budget backbone was changed to a two-layer budgeted GAT backbone after M0 triage showed the first readout was a training/backbone bottleneck.

## Final Checks

- `py_compile` passed.
- PubMed data sanity passed.
- `bpmc_k8` duplicate-selection smoke reported `duplicate_selected_edges = 0`.
- Final M0 and two bounded rescue runs completed.

