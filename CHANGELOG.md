# Changelog

## 0.1.0

First release.

- `scan(df, target)` checks every predictor against every conditioner for Simpson's paradoxes:
  rate/mean reversals for categorical predictors, and trend reversals for numeric predictors.
- Significance test on both the overall and the adjusted effect (`min_z`) to avoid false alarms.
- Plain-English explanations of why each reversal happens (group composition).
- `check(df, x, y, by)` to test one specific question.
- `Finding.plot()` before/after charts (with the optional `plot` extra).
- `load_berkeley()` (UC Berkeley 1973 admissions) and `make_example()` datasets.
