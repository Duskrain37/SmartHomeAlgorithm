# Synthetic Dataset Quality Report

- dataset_id: generated_100
- sample_count: 100
- reliability_score: 94.00
- verdict: PASS

## Scientific Methods
- Constraint Validation: full schema and bound checks
- Stratification Similarity: Jensen-Shannon divergence
- Duplicate Detection: SHA-256 canonical hash
- Bootstrap Stability: 95% CI of active-user mean

## Integrity
- invalid_records: 0
- preference_range_violations: 0
- records_without_active_users: 0
- duplicate_count: 0

## Split Quality
- split_counts: {'train': 69, 'test': 14, 'val': 17}
- observed_ratios: {'train': 0.69, 'val': 0.17, 'test': 0.14}
- ratio_abs_errors: {'train': 0.010000000000000009, 'val': 0.020000000000000018, 'test': 0.009999999999999981}
- js_divergence_by_split: {'train': 0.0, 'val': 0.0, 'test': 0.0}

## Stability
- active_user_mean: 3.9300
- active_user_ci95: [3.71, 4.140249999999998]
