# -*- coding: utf-8 -*-
"""
attribution_analysis.py

Driver-attribution analysis pipeline for:
Kaiser, D., Qu, J.J., Zhu, Z. "Multi-Sensor Satellite Monitoring and
Biophysical Driver Attribution of Harmful Algal Blooms across Ohio River
Navigation Pools, 2015-2024."

This script reproduces every quantitative result reported in Tables 1-3 and
the associated sensitivity analyses (Sections 3.2, 3.3, 3.5, 4.2 of the
manuscript) directly from the assembled pool-week panel. It supersedes the
earlier GLMM / random-split random forest pipeline (model_results_summary.txt,
glmm_summary.txt in prior project folders), which used a degenerate mixed
model and leakage-prone cross-validation and should not be treated as the
source of the published numbers.

Input
-----
pool_week_panel.csv : the assembled pool-week analytical panel (4,180 rows,
    19 pools, 2015-2024 bloom seasons). See the manuscript's Section 2 for
    full provenance of each column.

Usage
-----
    pip install pandas numpy scipy statsmodels scikit-learn pymannkendall
    python attribution_analysis.py [path_to_pool_week_panel.csv]

Output
------
Printed results for every table and sensitivity check in the manuscript,
plus a final reconciliation block that checks each headline number against
its published value and flags any mismatch.

Dependencies: pandas, numpy, scipy, statsmodels, scikit-learn, pymannkendall
"""

import sys
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score

try:
    import pymannkendall as mk
    HAVE_MK = True
except ImportError:
    HAVE_MK = False
    print("NOTE: pymannkendall not installed (pip install pymannkendall); "
          "Mann-Kendall trend sections will be skipped.\n")

# --------------------------------------------------------------------------- #
# CONFIG
# --------------------------------------------------------------------------- #
PANEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "pool_week_panel.csv"

RESPONSE   = "fai_mean"        # within-pool continuous target
OCC_TARGET = "bloom_detected"  # occurrence classifier target (0/1)

# Six Table 1 biophysical predictors. 'week' and 'year' are the temporal
# terms added for the "full" specification only.
BIO_PREDICTORS = [
    "water_temp_c", "thermal_accum_4wk",
    "precip_7d_mm", "precip_30d_mm",
    "discharge_cfs_mean", "residence_time_days",
]
TEMPORAL = ["week", "year"]

LANDCOVER_PREDICTORS = ["lc_urban_frac", "lc_forest_frac", "lc_agriculture_frac"]

RNG = 42

# Published anchors this script reconciles against (Kaiser, Qu & Zhu, in prep).
EXPECT = {
    "panel_rows":     4180,
    "model_n":        2486,
    "model_pools":    13,
    "r2_bio":         0.076,
    "r2_full":        0.124,
    "beta_temp_bio":  0.36,
    "beta_temp_full": 0.11,
    "auc_full":       0.67,
    "auc_bio":        0.64,
}


def banner(title):
    print("\n" + "=" * 76 + f"\n{title}\n" + "=" * 76)


def check(label, got, exp, tol):
    ok = got is not None and abs(got - exp) <= tol
    flag = "OK  " if ok else ">>  CHECK"
    got_s = "n/a" if got is None else f"{got:.4f}"
    print(f"  [{flag}] {label:32s} got {got_s:>10s}   expected ~{exp}")


# --------------------------------------------------------------------------- #
# LOAD
# --------------------------------------------------------------------------- #
def load_panel(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df[OCC_TARGET] = pd.to_numeric(df[OCC_TARGET], errors="coerce")
    return df


def standardize(df, cols):
    z = df.copy()
    for c in cols:
        z[c] = (df[c] - df[c].mean()) / df[c].std()
    return z


# --------------------------------------------------------------------------- #
# TABLE 1 - pool-clustered OLS (biophysics-only and full specifications)
# --------------------------------------------------------------------------- #
def fit_clustered_ols(df, predictors, label):
    needed = predictors + [RESPONSE, "pool"]
    complete = df.dropna(subset=needed).copy()
    z = standardize(complete, predictors + [RESPONSE])

    X = sm.add_constant(z[predictors])
    y = z[RESPONSE]
    model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": z["pool"]})

    print(f"\n--- Table 1 ({label}): n={len(complete)}, "
          f"pools={complete['pool'].nunique()}, R^2={model.rsquared:.4f} ---")
    print(model.summary2().tables[1].to_string())
    return model, complete


def table1_and_diagnostics(df):
    banner("TABLE 1: Within-pool driver models (pool-clustered OLS)")
    res_bio, complete_bio = fit_clustered_ols(df, BIO_PREDICTORS, "bio-only")
    res_full, complete_full = fit_clustered_ols(df, BIO_PREDICTORS + TEMPORAL, "full")

    banner("TABLE 2: VIF and 95% CIs (biophysics-only and full)")
    for label, predictors, complete in [
        ("bio-only", BIO_PREDICTORS, complete_bio),
        ("full", BIO_PREDICTORS + TEMPORAL, complete_full),
    ]:
        z = standardize(complete, predictors)
        X = sm.add_constant(z[predictors])
        vifs = {p: variance_inflation_factor(X.values, i + 1)
                for i, p in enumerate(predictors)}
        print(f"\nVIF ({label}):")
        for p, v in vifs.items():
            print(f"  {p:22s} {v:6.2f}")

    for label, model, complete, predictors in [
        ("bio-only", res_bio, complete_bio, BIO_PREDICTORS),
        ("full", res_full, complete_full, BIO_PREDICTORS + TEMPORAL),
    ]:
        z = standardize(complete, predictors)
        X = sm.add_constant(z[predictors])
        resid = model.resid
        bp = het_breuschpagan(resid, X)
        dw = durbin_watson(resid)
        print(f"\nResidual diagnostics ({label}): "
              f"Breusch-Pagan p={bp[3]:.4f}, Durbin-Watson={dw:.2f}")

    banner("Table 1 / Table 2-3 anchor reconciliation")
    check("panel rows", len(df), EXPECT["panel_rows"], 0)
    check("model n (bio-only)", len(complete_bio), EXPECT["model_n"], 0)
    check("model pools", complete_bio["pool"].nunique(), EXPECT["model_pools"], 0)
    check("R^2 (bio-only)", res_bio.rsquared, EXPECT["r2_bio"], 0.02)
    check("R^2 (full)", res_full.rsquared, EXPECT["r2_full"], 0.02)
    check("beta water_temp (bio)", res_bio.params.get("water_temp_c"),
          EXPECT["beta_temp_bio"], 0.05)
    check("beta water_temp (full)", res_full.params.get("water_temp_c"),
          EXPECT["beta_temp_full"], 0.05)

    return res_bio, res_full, complete_bio, complete_full


# --------------------------------------------------------------------------- #
# SECTION 3.3 SENSITIVITY: water-temperature source split
# --------------------------------------------------------------------------- #
def water_temp_source_check(df):
    banner("SENSITIVITY: water-temperature coefficient by source "
           "(observed vs. predicted)")
    needed = BIO_PREDICTORS + [RESPONSE, "pool", "water_temp_source"]
    complete = df.dropna(subset=needed).copy()

    for label, subset in [
        ("OBSERVED water temp", complete[complete["water_temp_source"] == "observed"]),
        ("PREDICTED water temp", complete[complete["water_temp_source"] == "predicted"]),
    ]:
        n_pools = subset["pool"].nunique()
        if len(subset) < 30 or n_pools < 2:
            print(f"{label}: n={len(subset)}, pools={n_pools} -- too small, skipped")
            continue
        z = standardize(subset, BIO_PREDICTORS + [RESPONSE])
        X = sm.add_constant(z[BIO_PREDICTORS])
        y = z[RESPONSE]
        model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": z["pool"]})
        ci = model.conf_int().loc["water_temp_c"]
        print(f"{label}: n={len(subset)}, pools={n_pools}  "
              f"beta={model.params['water_temp_c']:.3f}  "
              f"p={model.pvalues['water_temp_c']:.4g}  "
              f"95% CI [{ci[0]:.3f}, {ci[1]:.3f}]  R^2={model.rsquared:.3f}")


# --------------------------------------------------------------------------- #
# SECTION 3.4: between-pool land cover OLS
# --------------------------------------------------------------------------- #
def between_pool_landcover(df):
    banner("Between-pool land cover OLS (pool-season aggregated)")
    needed = LANDCOVER_PREDICTORS + [RESPONSE, "pool", "year"]
    complete = df.dropna(subset=needed).copy()
    agg = complete.groupby(["pool", "year"]).agg(
        fai_seasonal_mean=(RESPONSE, "mean"),
        **{p: (p, "first") for p in LANDCOVER_PREDICTORS},
    ).reset_index()

    X = sm.add_constant(agg[LANDCOVER_PREDICTORS])
    y = agg["fai_seasonal_mean"]
    model = sm.OLS(y, X).fit(cov_type="HC3")
    print(f"n={len(agg)} pool-seasons, R^2={model.rsquared:.3f}")
    print(model.summary2().tables[1].to_string())


# --------------------------------------------------------------------------- #
# SECTION 3.2 / 4.2: Mann-Kendall trend tests
# --------------------------------------------------------------------------- #
def trend_tests(df):
    if not HAVE_MK:
        return
    banner("TREND TESTS: detected bloom frequency and observation density")

    yearly = df.groupby("year").agg(
        freq=(OCC_TARGET, lambda x: x.mean(skipna=True)),
        mean_obs=("n_obs", "mean"),
    ).reset_index()
    yearly["freq_pct"] = yearly["freq"] * 100

    res_full = mk.original_test(yearly["freq_pct"].values)
    res_density = mk.original_test(yearly["mean_obs"].values)
    print(f"Full 2015-2024 detected-frequency trend: tau={res_full.Tau:.3f}, "
          f"p={res_full.p:.4f}, slope={res_full.slope:.2f} pp/yr")
    print(f"Full 2015-2024 observation-density trend: tau={res_density.Tau:.3f}, "
          f"p={res_density.p:.4f}")

    sub = yearly[yearly["year"] >= 2018]
    res_sub_freq = mk.original_test(sub["freq_pct"].values)
    res_sub_density = mk.original_test(sub["mean_obs"].values)
    corr = np.corrcoef(sub["freq_pct"], sub["mean_obs"])[0, 1]
    print(f"\n2018-2024 subperiod detected-frequency trend: "
          f"tau={res_sub_freq.Tau:.3f}, p={res_sub_freq.p:.4f}")
    print(f"2018-2024 subperiod observation-density trend: "
          f"tau={res_sub_density.Tau:.3f}, p={res_sub_density.p:.4f}")
    print(f"2018-2024 frequency-vs-density correlation: r={corr:.3f}")

    banner("SENSITIVITY: FAI threshold sweep (0.010-0.020)")
    for thresh in [0.010, 0.0125, 0.015, 0.0175, 0.020]:
        d = df.copy()
        alt = np.where(d["fai_mean"].notna(), (d["fai_mean"] > thresh).astype(float), np.nan)
        fill_mask = d[OCC_TARGET].notna() & d["fai_mean"].isna()
        alt[fill_mask.values] = 0.0
        alt[d[OCC_TARGET].isna().values] = np.nan
        d["bloom_alt"] = alt
        y2 = d.groupby("year")["bloom_alt"].mean().reset_index()
        y2["pct"] = y2["bloom_alt"] * 100
        res = mk.original_test(y2["pct"].values)
        print(f"  threshold={thresh:<7} prevalence={d['bloom_alt'].mean():.3f}  "
              f"tau={res.Tau:.3f}  p={res.p:.4f}  slope={res.slope:.2f} pp/yr")


# --------------------------------------------------------------------------- #
# TABLE 3: leave-one-year-out random forest (occurrence classifier)
# --------------------------------------------------------------------------- #
def loyo_rf(df, features):
    sub = df.dropna(subset=features + [OCC_TARGET]).copy()
    X, y, groups = sub[features].values, sub[OCC_TARGET].values, sub["year"].values

    logo = LeaveOneGroupOut()
    oof = np.full(len(y), np.nan)
    for tr, te in logo.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        m = RandomForestClassifier(n_estimators=500, random_state=RNG, n_jobs=-1)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]

    mask = ~np.isnan(oof)
    auc = roc_auc_score(y[mask], oof[mask])
    ap = average_precision_score(y[mask], oof[mask])
    acc = accuracy_score(y[mask], (oof[mask] > 0.5).astype(int))
    prevalence = y[mask].mean()
    return {"n": int(mask.sum()), "prevalence": prevalence,
            "auc": auc, "accuracy": acc, "average_precision": ap}


def table3(df):
    banner("TABLE 3: Leave-one-year-out random forest classifier "
           "(bloom occurrence)")
    results = {}
    for label, feats in [
        ("with temporal (full)", BIO_PREDICTORS + TEMPORAL),
        ("biophysics-only", BIO_PREDICTORS),
    ]:
        r = loyo_rf(df, feats)
        results[label] = r
        print(f"{label}: n={r['n']}  prevalence={r['prevalence']:.3f}  "
              f"AUC={r['auc']:.3f}  Accuracy={r['accuracy']:.3f}  "
              f"Average precision (PR-AUC)={r['average_precision']:.3f}  "
              f"(no-skill baseline={r['prevalence']:.3f})")

    banner("Table 3 anchor reconciliation")
    check("LOYO AUC (full)", results["with temporal (full)"]["auc"],
          EXPECT["auc_full"], 0.04)
    check("LOYO AUC (bio-only)", results["biophysics-only"]["auc"],
          EXPECT["auc_bio"], 0.04)
    return results


# --------------------------------------------------------------------------- #
# MAIN
# --------------------------------------------------------------------------- #
def main():
    df = load_panel(PANEL_PATH)
    print(f"Loaded {PANEL_PATH}: {len(df)} rows, {df['pool'].nunique()} pools, "
          f"{df['year'].nunique()} seasons ({df['year'].min()}-{df['year'].max()})")

    table1_and_diagnostics(df)
    water_temp_source_check(df)
    between_pool_landcover(df)
    trend_tests(df)
    table3(df)

    banner("Done. Review any '>>  CHECK' flags above before treating results "
           "as reconciled to the published manuscript.")


if __name__ == "__main__":
    main()
