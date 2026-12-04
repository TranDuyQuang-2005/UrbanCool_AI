# Model A results

## Controlled experiments

Phase 15 screened mean/climatology, Ridge, Random Forest, LightGBM, XGBoost and CatBoost under locked contracts. Ridge/A_EXTENDED was selected by validation on common coverage; native test MAE/RMSE/R² were 4.514/6.714/0.062 over 11,308 rows. Strong residual spatial autocorrelation and low extended-feature coverage prevented operational promotion.

Phase 16 found missing calendar features and target-support sensitivity. Its DW_CALENDAR diagnostic achieved 2024-H1 MAE 2.683 and R² 0.511, but the project decision remained `DATA_FEATURE_LIMITATION`.

Phase 17 matched-calendar heldout evaluation produced S1_CORE MAE 6.692, RMSE 7.919 and R² −0.401 over 510 rows. It showed that prior spatial CV did not generalize temporally; no checkpoint was promoted.

## Annual reconstruction research

Annual A4 adaptive reconstruction achieved MAE 1.612 and RMSE 2.322 on 15,082 accepted gated predictions, covering 38.628% of 39,044 masked evaluation rows. Sparse and near-zero support scenarios abstained completely. This is a masked reconstruction experiment, not validation on the 113,715 actually missing Annual targets.

A1 selected a train-mean baseline; therefore A1+IDW-residual is numerically equivalent to direct IDW. Any hybrid-superiority claim is rejected. All Model A results remain research-only.
