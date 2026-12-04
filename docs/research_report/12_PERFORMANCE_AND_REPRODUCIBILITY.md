# Performance, engineering and reproducibility

Canonical execution records task identity, attempt history, EECU, checksums, QC and remote state. Stage 1/2 evidence had mean 1.305, median 0.937 and maximum 6.133 EECU-s per task. Stage 3 tranche-1 used 140.869/750 EECU-s; the frozen full-run conservative projection at the package snapshot was 11,642.008/15,000 EECU-s including non-historical pilot evidence.

The scheduler was corrected so terminal QC-complete artifacts are not re-downloaded/revalidated on every loop. Independent explicit revalidation remains available. The post-tranche audit passed remote reconciliation, scientific QC and regression.

All controlled mutable paths use E-drive-first storage. The watchdog preserves remote work and pauses new submission only on absolute disk limits, sustained depletion risk or controlled writes to C:. Reproducibility artifacts include feature contracts, manifests, random seeds, split rules, hashes and independent validators.
