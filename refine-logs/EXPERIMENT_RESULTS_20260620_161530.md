# ELPA-GSSL Gate 0 Results

**Date**: 2026-06-20
**Results dir**: `/root/autodl-tmp/NEW_GCL/experiments/elpa_gssl/results/gate0_20260620_161134`
**Verdict**: **M0-SANITY-FAIL**
**Reason**: M0 sanity failed: actor elpa_full below raw_x by -7.829 pp; actor random_episode_labels within 0.5 pp of best real episode system; actor random_episode_labels not clearly worse than elpa_full

## Accuracy Gate Summary

| Dataset | Runs | ELPA Full | SSL Best | Best SSL | Comparable Best | Best Comparable | Delta SSL (pp) | Delta Comparable (pp) | Random | Delta Random (pp) | Raw X | Pseudo CE | Ridge No Grad | NaQ Proto | Content | PPR |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cora | 1 | 0.7735 | NA | NA | NA | NA | NA | NA | 0.7302 | NA | 0.5480 | NA | NA | NA | NA | NA |
| actor | 1 | 0.2737 | NA | NA | NA | NA | NA | NA | 0.2783 | NA | 0.3520 | NA | NA | NA | NA | NA |

## Strict Gate Rule

- PASS requires macro mean `elpa_full` minus strongest SSL control >= +1.0 pp.
- `elpa_full` must beat `pseudo_ce_bank`, `ridge_no_grad`, and `naq_style_proto` by >= +0.5 pp macro mean.
- At least 4/5 datasets must be no worse than strongest comparable control by more than -0.3 pp.
- At least 2/3 heterophily datasets must be non-negative vs strongest SSL control.
- `random_episode_labels` must be clearly worse than `elpa_full`.
- Only frozen embedding + logistic regression `test_acc` decides PASS/FAIL.

## Decision

ELPA-GSSL stops at M0 under the strict sanity gate. Do not run M1, role probes, full main experiments, diagnostics, or negative-result supplements.

## 下一步命令

```text
[$idea-discovery](/root/aris_repo/skills/skills-codex/idea-discovery/SKILL.md) ELPA-GSSL M0 sanity 失败后，停止该路线并切换到新的图节点分类正向方法 idea。
```
