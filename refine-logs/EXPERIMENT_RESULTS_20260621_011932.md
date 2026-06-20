# ProbeSketch-SSL Gate0 Results

**Date**: 2026-06-21
**Results dir**: `/tmp/probesketch_runner_smoke`
**Verdict**: **M0-PASS**

## Reason

M0 completed. Macro concat=0.8210, pca512=0.6042 (gap 21.679 pp), ae256=0.4719 (gap 34.917 pp).

## Dataset Summary

```csv
dataset,raw_x_lr,basis_concat_lr,basis_pca_512_lr,basis_autoencoder_256_lr,best_single_basis_block_lr,gap_concat_minus_pca512_pp,gap_concat_minus_ae_pp
cora,0.5479704797047971,0.8210332103321033,0.6042435424354243,0.47186346863468637,0.8288745387453874,21.678966789667896,34.91697416974169
```

## Next Command

```text
python experiments/probesketch_ssl/run_gate0_m0_m1.py --stage m1 --results_dir /tmp/probesketch_runner_smoke --device cuda:0 --resume
```
