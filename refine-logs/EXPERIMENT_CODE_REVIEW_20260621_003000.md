# ProbeSketch-SSL Experiment Code Review

**Date**: 2026-06-21  
**Reviewer backend**: Codex sub-agent, not Claude MCP  
**Reviewer agent**: `019ee601-d6fe-7122-a97c-1616b2e3f3ed`  
**Reasoning effort**: `xhigh`  
**Implementation reviewed**:

- `experiments/probesketch_ssl/probesketch_ssl_pilot.py`
- `experiments/probesketch_ssl/run_gate0_m0_m1.py`

## Initial Review Verdict

**NO-GO before fixes.**

Blocking issues found:

- rank/full variants did not implement block-dropout consensus rank targets
- Gate0 did not check `probesketch_full` dimension <= 512
- full-vs-ablation comparison was unfair because ablations defaulted to 256d while full used 512d
- Gate0 could pass even while losing to GRACE/BGRL/GraphMAE lite controls
- `--resume` could accept stale JSON and duplicate rows

## Fixes Applied

- Added block-dropout consensus anchor-rank targets with `num_blockdrop_views` and `min_keep_blocks`.
- Changed default `ablation_dim` to 512 for same-dimensional ablation comparison.
- Added Gate0 hard checks for full dimension <= 512, SSL best control when included, and AE margin.
- Made resume require exact command match and de-duplicate rows by `run_id`.
- Added `train_acc`, runner hyperparameter forwarding, basis preprocessing metadata, and `uses_labels_for_model_selection` for the oracle single-block baseline.

## Re-Review Verdict

The reviewer found one remaining blocking issue:

- `DataFrame.to_markdown()` required optional `tabulate`; the environment could complete runs but crash while writing the final report.

## Final Fix

Added a `table_block()` fallback that writes CSV fenced blocks when `to_markdown()` is unavailable.

## Local Verification

- `python3 -m py_compile experiments/probesketch_ssl/probesketch_ssl_pilot.py experiments/probesketch_ssl/run_gate0_m0_m1.py`
- `data_sanity` smoke on Cora
- `basis_pca_256_lr` smoke on Cora
- `probesketch_dim128` one-epoch smoke on Cora
- `probesketch_rank_only` one-epoch smoke confirming `rank_target=block_dropout_consensus_anchor_distribution`
- Cora-only M0 runner smoke confirming `gate_verdict.json` and `EXPERIMENT_RESULTS.md` write successfully without `tabulate`

## Final Deploy Verdict

**GO for M0/M1 Gate0 deployment.**
