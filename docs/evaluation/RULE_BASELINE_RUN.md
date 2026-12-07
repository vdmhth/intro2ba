# Rule baseline run

Run from the repository root after placing the full timeline dataset at the
local path (the data directory is not versioned):

```powershell
python -m scripts.evaluate_rule_baselines `
  --data data/interim/full_data.parquet.gzip `
  --train-end 281 `
  --val-end 335 `
  --scope transfer_cash_out `
  --out reports/evaluation/rule_baselines_validation.csv
```

This evaluates three transparent baselines on Validation only:
`isFlaggedFraud`, `amount > 634000`, and their OR combination. The amount
cutoff is the approximate outlier boundary documented in `docs/feature_spec_da.md`;
it is a heuristic and must not be described as a tuned policy.

If the team approves both business cost assumptions, pass them explicitly:

```powershell
--review-cost-per-fp 5 --loss-fraction 0.1
```

The example numbers above are illustrative only; replace them with values
approved by the team. Without both assumptions, monetary total cost remains
null. Do not run this script against Test to tune a rule.
