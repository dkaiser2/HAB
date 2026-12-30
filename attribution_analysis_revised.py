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
SCENE_COUNTS_PATH = "ohio_scene_counts_recomputed.csv"   # per-pool-week HLS scene counts recomputed in Earth Engine (ohio_sensor_ndci_check.ipynb)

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
    "auc_full":       0.66,   # revised: valid-FAI labels only (was 0.67 on n = 2,789)
    "auc_bio":        0.62,   # revised (was 0.64)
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
    # REVISION: pool-weeks with no valid FAI cannot be classified. The assembled panel labels
    # them 0 (not bloom) when a scene exists; here they are set to missing so that annual
    # detection frequency uses valid-FAI pool-weeks as the denominator and the classifier is
    # trained and scored only on classifiable pool-weeks (n = 2,486 for the Ohio panel).
    df["bloom_detected_asassembled"] = df[OCC_TARGET]
    df.loc[df["fai_mean"].isna(), OCC_TARGET] = np.nan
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
        alt = np.where(d["fai_mean"].notna(), (d["fai_mean"] >= thresh).astype(float), np.nan)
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
# REVISION ANALYSES (Sections 3.7.1-3.7.3 of the revised manuscript)
# --------------------------------------------------------------------------- #
def revision_analyses(df):
    import statsmodels.formula.api as smf
    d = df.copy()
    d["valid"] = d["fai_mean"].notna(); d["scene"] = d["n_obs"] > 0
    d["bl"] = d["fai_mean"] >= 0.015

    banner("TABLE 6: annual detection frequency by denominator")
    g = d.groupby("year")
    t6 = pd.DataFrame({
        "scene_%": g["scene"].mean() * 100, "valid_FAI_%": g["valid"].mean() * 100,
        "flagged": g["bl"].sum(),
        "freq_scene_denom_%": g.apply(lambda x: 100 * x["bl"].sum() / x["scene"].sum()),
        "freq_valid_denom_%": g.apply(lambda x: 100 * x["bl"].sum() / x["valid"].sum()),
        "flagged_with_NDCI>0_%": g.apply(lambda x: 100 * (x[x["bl"]]["ndci_mean"] > 0).mean())})
    print(t6.round(1).to_string())
    if HAVE_MK:
        for lo in (2015, 2018):
            s = t6.loc[lo:, "freq_valid_denom_%"]; r = mk.original_test(s.values)
            print(f"valid-FAI denominator {lo}-2024: tau={r.Tau:.3f} p={r.p:.4f} slope={r.slope:.2f} pp/yr")

    banner("TABLE 7: water-temperature coefficient under alternative seasonality controls")
    c = d.dropna(subset=["fai_mean"] + BIO_PREDICTORS + TEMPORAL).copy()
    for v in BIO_PREDICTORS + ["fai_mean"] + TEMPORAL:
        c["z_" + v] = (c[v] - c[v].mean()) / c[v].std(ddof=0)
    c["pg"] = c["pool"].astype("category").cat.codes
    Z = " + ".join("z_" + v for v in BIO_PREDICTORS)
    for label, extra in [("bio-only", ""), ("+ year", " + z_year"), ("+ week", " + z_week"),
                         ("+ week FE", " + C(week)"), ("+ week FE + linear year", " + C(week) + z_year"),
                         ("+ week FE + year FE", " + C(week) + C(year)"),
                         ("+ week, year, pool FE", " + C(week) + C(year) + C(pool)")]:
        m = smf.ols(f"z_fai_mean ~ {Z}{extra}", c).fit(cov_type="cluster", cov_kwds={"groups": c["pg"]})
        ci = m.conf_int().loc["z_water_temp_c"]
        print(f"  {label:26s} beta={m.params['z_water_temp_c']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] "
              f"p={m.pvalues['z_water_temp_c']:.3f} R2={m.rsquared:.3f}")
    clim = c.groupby("week")["water_temp_c"].transform("mean")
    print("  share of water-temperature variance explained by week: %.3f" %
          (1 - ((c["water_temp_c"] - clim) ** 2).sum() / ((c["water_temp_c"] - c["water_temp_c"].mean()) ** 2).sum()))

    banner("TABLE 8: leave-one-year-out RF, predictor sets (valid-FAI labels, same settings as Table 3)")
    lc = LANDCOVER_PREDICTORS + ["lc_wetland_frac"]
    common = d.dropna(subset=BIO_PREDICTORS + TEMPORAL + lc + [OCC_TARGET])
    rng = np.random.default_rng(7)
    for label, feats in [("drivers only", BIO_PREDICTORS), ("drivers + land cover", BIO_PREDICTORS + lc),
                         ("drivers + year", BIO_PREDICTORS + ["year"]), ("drivers + week", BIO_PREDICTORS + ["week"]),
                         ("drivers + week + year", BIO_PREDICTORS + TEMPORAL), ("week only", ["week"]),
                         ("week + year", TEMPORAL)]:
        sub = d.dropna(subset=BIO_PREDICTORS + TEMPORAL + [OCC_TARGET]) if "land cover" not in label else common
        X, y, grp = sub[feats].values, sub[OCC_TARGET].values.astype(int), sub["year"].values
        p = np.zeros(len(y))
        for yr in np.unique(grp):
            te = grp == yr
            p[te] = RandomForestClassifier(n_estimators=500, random_state=RNG, n_jobs=-1).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
        bs = [roc_auc_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(400))]
        print(f"  {label:22s} n={len(y)} AUC={roc_auc_score(y, p):.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}] "
              f"AP={average_precision_score(y, p):.3f} acc={accuracy_score(y, p > .5):.3f}")

def scene_audit(df):
    """Scene density, availability and minimum-scene restrictions using scene counts recomputed in Earth Engine.
    Reproduces the figures in Sections 3.1, 3.7.1 and 4.2 and Figures 1, 2 and 4. The panel's own n_obs field is NOT used:
    it exceeded the true scene count in eight of ten seasons (equal only in 2015 and 2021)."""
    import os
    import pymannkendall as mk
    banner("SCENE AUDIT (recomputed HLS scene counts)")
    if not os.path.exists(SCENE_COUNTS_PATH):
        print(f"  {SCENE_COUNTS_PATH} not found; skipping (create it with ohio_sensor_ndci_check.ipynb)")
        return
    key = ["pool", "year", "week"]
    sc = pd.read_csv(SCENE_COUNTS_PATH).drop_duplicates(key)
    sc["scenes"] = sc["n_s2"] + sc["n_l30"]
    m = df.merge(sc[key + ["scenes", "n_s2", "n_l30"]], on=key, how="left")
    assert m["scenes"].notna().all(), "scene counts missing for some pool-weeks"
    n = len(m)
    has, valid = int((m["scenes"] > 0).sum()), int(m["fai_mean"].notna().sum())
    print(f"  pool-weeks {n}; with >=1 scene {has} ({has / n:.1%}); no scene {n - has}; valid FAI {valid} ({valid / n:.1%}); "
          f"scenes but no valid FAI {has - valid}")
    print(f"  panel n_obs equals true count in {(m['n_obs'] == m['scenes']).mean():.1%} of pool-weeks; panel >= true in {(m['n_obs'] >= m['scenes']).mean():.1%}")
    print(f"  total scenes {int(m['scenes'].sum())}; mean per pool-week {m['scenes'].mean():.1f}; Landsat share {m['n_l30'].sum() / m['scenes'].sum():.1%}")
    by = m.groupby("year").agg(scenes_pw=("scenes", "mean"), l30=("n_l30", "sum"), s2=("n_s2", "sum"))
    by["landsat_%"] = 100 * by.l30 / (by.l30 + by.s2)
    print(by[["scenes_pw", "landsat_%"]].round(1).T.to_string())
    for lo, hi in ((2015, 2024), (2018, 2024)):
        t = mk.original_test(by.loc[lo:hi, "scenes_pw"].values)
        print(f"  scene density {lo}-{hi}: tau = {t.Tau:.2f}, p = {t.p:.4f}")
    v = m[m["fai_mean"].notna()].copy(); v["flag"] = (v["fai_mean"] >= 0.015).astype(int)
    ann = v.groupby("year")["flag"].mean() * 100
    r, p = stats.pearsonr(by["scenes_pw"].values, ann.values)
    print(f"  annual density vs detection frequency: r = {r:.2f}, p = {p:.3f}; pool-week level r = {v['scenes'].corr(v['flag']):.3f}")
    print("  share with valid FAI by scene count:",
          m.groupby(pd.cut(m["scenes"], [-1, 0, 1, 2, 4, 9, 1000]), observed=True)["fai_mean"].apply(lambda x: round(x.notna().mean(), 3)).to_dict())
    for k in (3, 5, 10):
        s = v[v["scenes"] >= k]
        a = s.groupby("year")["flag"].agg(["mean", "size"]); a["mean"] *= 100
        t = mk.original_test(a["mean"].values)
        print(f"  >= {k:2d} scenes: n = {len(s)}, years = {len(a)}, tau = {t.Tau:.2f}, p = {t.p:.3f}, 2023 = {a.loc[2023, 'mean']:.1f}%")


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
    revision_analyses(df)
    scene_audit(df)

    banner("Done. Review any '>>  CHECK' flags above before treating results "
           "as reconciled to the published manuscript.")


if __name__ == "__main__":
    main()