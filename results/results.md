# Experiment results — Adult Dataset (official test split)

| System | Acc | Prec (>50K) | Rec (>50K) | F1 (>50K) | Macro F1 | Rules | Mean conds |
|---|---|---|---|---|---|---|---|
| baseline_majority | 0.754 | 0.000 | 0.000 | 0.000 | 0.430 | 1 | 0.0 |
| ERS | 0.773 | 0.530 | 0.667 | 0.591 | 0.717 | 13 | 2.85 |
| SCRL | 0.827 | 0.725 | 0.475 | 0.574 | 0.733 | 120 | 3.88 |

**baseline_majority** confusion: TN=11360, FP=0, FN=3700, TP=0
**ERS** confusion: TN=9167, FP=2193, FN=1231, TP=2469
**SCRL** confusion: TN=10691, FP=669, FN=1941, TP=1759

ERS/SCRL prediction agreement: 81.0%
