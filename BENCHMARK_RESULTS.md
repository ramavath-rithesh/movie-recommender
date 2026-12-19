# ALS Benchmark Results

## Dataset
MovieLens Latest Small

## Evaluation Setup
- Random state: `42`
- Baseline: 30 factors, regularization 0.1, 10 iterations
- Metrics: RMSE (lower is better) and Precision@10 (higher is better)

## Results

| Factors | Regularization | Iterations | RMSE | Precision@10 |
|---:|---:|---:|---:|---:|
| 30 | 0.10 | 10 | 0.862 | 0.079 |
| 20 | 0.10 | 10 | 0.868 | 0.071 |
| 50 | 0.10 | 10 | 0.858 | 0.085 |
| 30 | 0.05 | 15 | 0.890 | 0.049 |
| 30 | 0.20 | 15 | 0.863 | 0.098 |

## Observations

- The 50-factor configuration achieved the lowest RMSE (0.858).
- The configuration with regularization 0.20 and 15 iterations achieved the highest Precision@10 (0.098).
- Lower regularization (0.05) performed worse on both metrics in this experiment.
- The results show a trade-off between rating prediction accuracy and recommendation precision.

## Conclusion

Changing ALS hyperparameters affected the two evaluation metrics differently. No single tested configuration achieved the best result on both metrics.

These results are from one fixed train/test split and should be validated on additional splits before drawing broader conclusions.
