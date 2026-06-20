# ProbeSketch-SSL Gate0 Results

**Date**: 2026-06-21  
**Plan**: `refine-logs/EXPERIMENT_PLAN.md`  
**M0 results**: `experiments/probesketch_ssl/results/gate0_20260621_m0/`  
**M1 partial results**: `experiments/probesketch_ssl/results/gate0_20260621_m1/`  
**Verdict**: **Gate0-FAIL / stopped early after Cora 3 splits**

## Summary

M0 passed: high-dimensional `basis_concat_lr` remained meaningfully stronger than compact generic controls, so a compact-sketch method was worth a strict M1 pilot.

M1 was stopped early after completing all Cora split0/1/2 variants. This is enough to reject the current ProbeSketch implementation under the project's positive-method objective: `probesketch_full` is far below `basis_concat_lr`, below `basis_autoencoder_256_lr`, and below the strongest lightweight SSL control on Cora.

The remaining 4 datasets were not launched to completion because the Cora result already violates multiple hard Gate0 criteria and continuing would spend time on a route that cannot currently support the intended positive method paper.

## M0 Result

| Metric | Value |
|---|---:|
| Macro `basis_concat_lr` | 0.6058 |
| Macro `basis_pca_512_lr` | 0.4857 |
| Macro `basis_autoencoder_256_lr` | 0.5421 |
| Concat - PCA512 | +12.009 pp |
| Concat - AE256 | +6.362 pp |

## M1 Cora Means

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

## Hard Gate Violations

| Criterion | Required | Observed on Cora |
|---|---:|---:|
| Full vs `basis_concat_lr` | >= +1.0 pp macro | -18.158 pp |
| Full vs `basis_pca_512_lr` | >= +0.7 pp macro | +5.058 pp |
| Full vs `basis_autoencoder_256_lr` | positive margin | -12.069 pp |
| Full vs strongest SSL control | >= 0 pp | -16.559 pp vs `grace_lite` |
| Full beats same-dim ablations | positive margin | fails; `rank_only` is +8.764 pp over full |

## Decision

Stop the current ProbeSketch-SSL route. Do not run full M1, strong baseline matrices, diagnostic supplements, or paper writing for this implementation.

The useful information retained is that `basis_concat_lr` is a very strong teacher/killer baseline, but the current probe/rank/VICReg student does not preserve enough of its linearly useful signal. The next action should return to positive-method idea discovery rather than trying to rescue ProbeSketch with diagnostic variants.

## Reproduce / Resume

M0:

```text
python experiments/probesketch_ssl/run_gate0_m0_m1.py --stage m0 --results_dir experiments/probesketch_ssl/results/gate0_20260621_m0 --device cuda:0 --resume
```

Partial M1:

```text
python experiments/probesketch_ssl/run_gate0_m0_m1.py --stage m1 --results_dir experiments/probesketch_ssl/results/gate0_20260621_m1 --device cuda:0 --resume
```

Recommended next command:

```text
[$idea-discovery](/root/aris_repo/skills/skills-codex/idea-discovery/SKILL.md) ProbeSketch-SSL Gate0 失败后，停止该路线并寻找新的图自监督/图对比学习正向方法 idea。
```
