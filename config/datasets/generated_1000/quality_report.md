# Synthetic Dataset Quality Report

- dataset_id: generated_1000
- sample_count: 1000
- reliability_score: 99.10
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
- split_counts: {'val': 153, 'train': 700, 'test': 147}
- observed_ratios: {'train': 0.7, 'val': 0.153, 'test': 0.147}
- ratio_abs_errors: {'train': 0.0, 'val': 0.0030000000000000027, 'test': 0.0030000000000000027}
- js_divergence_by_split: {'train': 0.0, 'val': 0.0, 'test': 0.0}

## Stability
- active_user_mean: 3.8250
- active_user_ci95: [3.757, 3.894]
