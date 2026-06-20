# BPMC Experiment Tracker

| Block | Status | Notes |
|---|---|---|
| M0 Cora implementation sanity | pending | Not launched in this idea-discovery turn. |
| M1 split0 smoke | pending | Launch only after M0 passes. |
| 3-split Gate0 expansion | pending | Launch only if split0 smoke is positive. |
| Result-to-claim | pending | Required before any full experiment matrix. |

## Stop Rules

- Stop if M0 fails.
- Stop if split0 macro mean does not beat direct controls.
- Stop if `no_boundary` or `random_merge` matches full BPMC.
- Stop if any leakage is found.
