# Verified held-out results

| Task | Selected model | Test observations | Key metrics |
| --- | --- | ---: | --- |
| PHA classification | Random forest class weight | 187,721 | Precision 16.5%, recall 67.3%, F1 0.265, ROC-AUC 0.994, average precision 0.212 |
| Diameter regression | Random forest (log target) | 27,242 | R² 0.840, RMSE 4.018 km, MAE 0.451 km |

Evaluation uses held-out catalog data. For the full report, see the evaluation outputs in this directory.
