# BPMC Experiment Tracker

| Block | Status | Notes |
|---|---|---|
| M0 Cora implementation sanity | failed-after-rescue | Final M0 v3: full BPMC 0.8058 vs best GCN/GAT 0.8418; full loses to random and no-boundary. |
| M1 split0 smoke | not-launched | Blocked because M0 did not pass after bounded rescue. |
| Gate miss triage | completed | Two minimal rescue iterations used: degree-hybrid selector and residual selector. |
| 3-split Gate0 expansion | not-launched | Requires positive M1 smoke; not reached. |
| Result-to-claim | not-launched | Not appropriate because BPMC did not pass M0. |

## Gate Miss Triage

- M0 miss was not treated as instant abandonment: implementation issues were fixed, then two minimal rescue attempts were run.
- Rescue 1 hypothesis: raw cosine misses structural boundary evidence; minimal change: degree-hybrid selector.
- Rescue 2 hypothesis: boundary evidence is captured by residual-to-neighborhood disagreement; minimal change: residual selector.
- Both rescues failed: full BPMC remained below `random_merge` or `no_boundary`, and below best GCN/GAT by more than 3pp.
- Decision: stop BPMC current route and pivot; do not continue small tuning.

