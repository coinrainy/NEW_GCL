# Experiment Tracker: NIR-GCL

**Date**：2026-06-18

| ID | Experiment | Dataset | Status | Success criterion | Notes |
|---|---|---|---|---|---|
| P0-1 | Implement low/high/equal/NIR modes | Cora | pending | training/eval no crash | Start from GRACE-style code. |
| P0-2 | Diagnostic sanity | Cora, CiteSeer | pending | `r_i` has non-collapsed distribution | Check degree correlation. |
| P1-1 | CSBM sweep | synthetic | pending | `alpha_i` correlates with local homophily | Decisive attribution test. |
| P2-1 | Real pilot, homophily | Cora, CiteSeer, PubMed | pending | no degradation vs equal fusion | 3 seeds first. |
| P2-2 | Real pilot, heterophily | Chameleon, Squirrel, Actor | pending | beats equal fusion on 2/3 | 3 seeds first. |
| P3-1 | Full 10-run random 10/10/80 | standard homophily datasets | pending | mean±std table | Only after pilots pass. |
| P3-2 | Full Geom-GCN splits | heterophily datasets | pending | mean±std table | Only after pilots pass. |
