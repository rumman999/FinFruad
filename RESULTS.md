# Results

## Run: 2026-07-23T02:13:41.865670

- Model: `xgboost_v1_2026-07-23.pkl`
- Dataset: `data/processed/paysim_400k.csv`
- Seed: `42`

### Test Metrics

| Metric | Value |
|--------|-------|
| accuracy | 0.9999 |
| balanced_accuracy | 0.9979 |
| precision | 0.9976 |
| recall | 0.9959 |
| f1 | 0.9968 |
| roc_auc | 0.9997 |
| pr_auc | 0.9980 |
| mcc | 0.9967 |

### Confusion Matrix

| | Pred Neg | Pred Pos |
|---|---|---|
| Actual Neg | 58765 | 3 |
| Actual Pos | 5 | 1227 |

---

<!-- Populated by training/train.py -->

