---
type: experiment
node_id: exp:probesketch_ssl_gate0_20260621
title: "ProbeSketch-SSL Gate 0 M0/M1"
status: stopped_early
outcome: gate0_fail
created: 2026-06-21
updated: 2026-06-21
method: idea:probesketch_ssl
results_dir: experiments/probesketch_ssl/results/gate0_20260621_m1
reviewer_source: multi_agent_v1.spawn_agent
review_agent_id: 019ee601-d6fe-7122-a97c-1616b2e3f3ed
---

# ProbeSketch-SSL Gate 0 M0/M1

## Scope

Accuracy-first Gate0 for ProbeSketch-SSL under frozen logistic regression node classification.

- M0: verify whether high-dimensional `basis_concat_lr` is a meaningful killer baseline against compact PCA/AE controls.
- M1: planned 5 datasets x 3 seeds/splits x method/control variants; stopped early after Cora split0/1/2 completed because hard criteria were already violated.
- Primary metric: frozen embedding + logistic regression `test_acc`.
- Training is self-supervised; evaluation uses dataset ground-truth labels only for linear probe fitting/selection.

## Verdict

**Gate0-FAIL / stopped early after Cora three splits**.

M0 passed, but M1 partial failed the positive-method gate:

- `probesketch_full` vs `basis_concat_lr`: **-18.158pp** on Cora.
- `probesketch_full` vs `basis_autoencoder_256_lr`: **-12.069pp** on Cora.
- `probesketch_full` vs strongest SSL control `grace_lite`: **-16.559pp** on Cora.
- `probesketch_rank_only` is **+8.764pp** over full, so the full objective is not supported by its same-dim ablations.

## Cora Summary

| Variant | Mean test acc |
|---|---:|
| `basis_concat_lr` | 0.8196 |
| `best_single_basis_block_lr` | 0.8193 |
| `grace_lite` | 0.8037 |
| `graphmae_lite` | 0.7689 |
| `bgrl_lite` | 0.7634 |
| `basis_autoencoder_256_lr` | 0.7588 |
| `probesketch_rank_only` | 0.7257 |
| `probesketch_dim128` | 0.6730 |
| `probesketch_dim256` | 0.6610 |
| `probesketch_no_vicreg` | 0.6473 |
| `probesketch_full` | 0.6381 |
| `probesketch_probe_only` | 0.6024 |
| `basis_random_proj_256_lr` | 0.5943 |
| `basis_pca_512_lr` | 0.5875 |
| `raw_x_lr` | 0.5454 |

## Decision Boundary

Stop ProbeSketch-SSL. Do not run the remaining M1 datasets, strong baseline matrices, diagnostic supplements, or negative-result follow-ups. Return to positive-method idea discovery.

## Related Files

- `experiments/probesketch_ssl/probesketch_ssl_pilot.py`
- `experiments/probesketch_ssl/run_gate0_m0_m1.py`
- `experiments/probesketch_ssl/results/gate0_20260621_m0/bridge_summary.json`
- `experiments/probesketch_ssl/results/gate0_20260621_m0/gate_verdict.json`
- `experiments/probesketch_ssl/results/gate0_20260621_m1/bridge_summary.json`
- `experiments/probesketch_ssl/results/gate0_20260621_m1/gate_verdict.json`
- `refine-logs/EXPERIMENT_RESULTS.md`
- `refine-logs/EXPERIMENT_TRACKER.md`
- `refine-logs/EXPERIMENT_CODE_REVIEW.md`
