# Frozen evaluation · 29 December 2026 UTC

Written after inspection of file paths and configuration clocks, before downloading
new run files or fitting. Previous exploration knew aggregate outcomes for
Nanjing 49–51 only. Source xcpcio/board-data 41b2755ada9e0b2d5c43bb0bdc03ecdea3dc88d5.

Pool those three Nanjing contests for training. Lock all three later 51st
regional main events identified in the archive (Shenyang, Shanghai, Nanchang)
as one test set. No updating between events, tuning or selection on test.
Report any incompatible source as a failure. One row per team with a submission
in [0,240 min). Include all such IDs regardless of division or later activity.
Label any first acceptance of a team/problem in [240,300 min). Use elapsed
submission time and eventual verdict. Repeat with features and eligibility
ending at 235 min, unchanged target and retrained models. Report coverage change.

Compare pooled training prevalence, logistic on solved count, multivariable
logistic (primary) and pooled logistic first-event hazard with four 15-minute
interval intercepts and fixed snapshot covariates. Standardize numeric predictors,
L2 C=1. Include solved and remaining counts, attempt and recency measures,
unsolved work and peer solve fractions at cutoff. No identifiers or final
difficulty. Primary comparison is mean across contests of multivariable minus
solved-only Brier. Show each contest, five equal probability bins and counts,
and illustrative errors. No inference from three contests. Check an independent
batch scorer against chronological replay for all teams. No rank estimates
without verified eligibility and final standings.
