# econ5200-lab17-classification

# Classification: Ranking Is Not Calibration

## Objective
Show that a model can rank borrowers well and still output probabilities that are wrong, and measure what that costs.

## Methodology
- Simulated 8,000 loans from a known default model, so the true default probabilities were available for comparison.
- Fitted a logistic regression and a random forest on the same data and compared their AUCs.
- Checked the range of the forest's predicted probabilities against the range of the true ones.
- Refit the forest on a class-balanced sample and compared its mean predicted default rate to the true default rate.
- Fitted Platt scaling on held-out rows and re-scored the forest's predictions.
- Compared Brier scores and AUC before and after scaling.
- Assigned a cost to each decision, with a missed default costing 8 times a false alarm, and totalled the cost per 1,000 decisions before and after calibration.
- Wrote my own expected calibration error function instead of relying on a library implementation.
- Packaged the evaluation as a module that reports discrimination and calibration as separate numbers.

## Key Findings
- The logistic regression scored an AUC of 0.8389 and the random forest 0.8232, so the two were close on ranking.
- The forest's predictions never went above 0.735, meaning it could not express high confidence in a default no matter how risky the borrower was.
- Rebalancing the training sample did not fix this. AUC stayed about the same at 0.8249, but the mean predicted default rate came out at 38.8% against a true rate of 13.3% — the model was now wrong in the other direction.
- Platt scaling on held-out rows cut the Brier score from 0.1710 to 0.0930 and left AUC unchanged. The ordering of borrowers never changed; only the numbers attached to them did.
- My expected calibration error dropped from 0.2613 to 0.0242 over the same step.
- With a missed default costing 8 times a false alarm, the miscalibrated model cost 791.7 per 1,000 decisions against 508.3 for the calibrated one. The AUC gave no warning of this gap.
- The practical conclusion: AUC answers whether the ranking is right, and it cannot answer whether the probabilities are. Any report that gives only one of the two is incomplete, which is why the module returns both.
