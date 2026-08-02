# Driver-attribution analysis pipeline

Code and data supporting:

> Kaiser, D., Qu, J.J., Zhu, Z. "Multi-Sensor Satellite Monitoring and
> Biophysical Driver Attribution of Harmful Algal Blooms across Ohio River
> Navigation Pools, 2015-2024." (in review)

## Files

- **`pool_week_panel.csv`** — the assembled pool-week analytical panel.
  4,180 rows (19 Ohio River navigation pools × 22 bloom-season weeks × 10
  seasons, 2015-2024). Each row joins Harmonized Landsat Sentinel-2 bloom
  indices to streamflow, water temperature, precipitation, land cover, and
  water-quality predictors from public archives. See the manuscript's
  Section 2 for full column provenance and processing details.

- **`attribution_analysis.py`** — reproduces every quantitative result in
  Tables 1-3 and the associated sensitivity analyses directly from the
  panel: pool-clustered OLS driver models, VIF/CI diagnostics, the
  between-pool land-cover regression, Mann-Kendall trend tests (including
  the FAI-threshold and observation-density sensitivity checks), and the
  leave-one-year-out random forest occurrence classifier (ROC-AUC and
  average precision).

## Usage

```bash
pip install pandas numpy scipy statsmodels scikit-learn pymannkendall
python attribution_analysis.py pool_week_panel.csv
```

The script prints every table and sensitivity result, then a final
reconciliation block that checks each headline number against its
published value and flags any mismatch (`>> CHECK`) versus a match
(`OK`). Running it against the included panel should reproduce every
`OK` flag with no discrepancies.

## A note on other files in this repository

`HAB Monitor`, `HABAlert_v3`, and `hab_monitor_simplified.ipynb` are the
code for the associated operational multi-river monitoring tool (Ohio,
Potomac, Mississippi, Delaware), described separately in the manuscript's
discussion of operational applications. They are a different codebase
from the driver-attribution analysis above and are not required to
reproduce the paper's statistical results.

Earlier files that may still circulate in project folders elsewhere
(`model_results_summary.txt`, `glmm_summary.txt`, and their associated
figures) reflect a superseded modeling approach (a degenerate mixed model
and a leakage-prone random train/test split) and do **not** match the
published results. `attribution_analysis.py` is the corrected pipeline
and the authoritative source for all reported numbers.
