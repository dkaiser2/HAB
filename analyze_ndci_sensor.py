"""Analyze the Earth Engine exports for reviewer comments A2/A3.

usage: python analyze_ndci_sensor.py PANEL_CSV EXPORT_DIR
  PANEL_CSV   pool_week_panel.csv (Paper 2 panel)
  EXPORT_DIR  folder holding ohio_s2_ndci_YYYY.csv and ohio_sensor_counts_YYYY.csv
"""
import sys, glob, numpy as np, pandas as pd
from scipy.stats import kendalltau, theilslopes
panel_csv, exp = sys.argv[1], sys.argv[2]
THR = 0.015
panel = pd.read_csv(panel_csv)
s2 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{exp}/ohio_s2_ndci_*.csv'))])
cn = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{exp}/ohio_sensor_counts_*.csv'))])
key = ['pool', 'year', 'week']

def mk(s):
    k = kendalltau(s.index, s.values); return k.statistic, k.pvalue, theilslopes(s.values, s.index)[0]

# ---- (2) Landsat share by year -------------------------------------------------
g = cn.groupby('year')[['n_s2', 'n_l30', 's2_valid_px', 'l30_valid_px']].sum()
out = pd.DataFrame({'scenes_total': g.n_s2 + g.n_l30,
                    'landsat_share_scenes_%': 100 * g.n_l30 / (g.n_s2 + g.n_l30),
                    'landsat_share_valid_px_%': 100 * g.l30_valid_px / (g.l30_valid_px + g.s2_valid_px)})
print('\nLandsat share by year (scene counts and valid-pixel counts):\n', out.round(1).to_string())
out.to_csv('landsat_share_by_year.csv')

# ---- (1) same-image NDCI comparison, Sentinel-2 only ---------------------------
d = s2.dropna(subset=['fai_mean_s2', 'ndci_re_mean', 'ndci_nir_mean']).merge(panel[key + ['fai_mean']], on=key, how='left')
print('\nSentinel-2 pool-weeks with valid FAI:', len(d))
# check: does the S2-only FAI reproduce the panel FAI where S2 dominates? (aggregation check)
both = d.dropna(subset=['fai_mean'])
print('corr(S2-only FAI, panel FAI) = %.3f, n = %d (should be high; if low, align aggregation/mask with Paper 2)' % (both.fai_mean_s2.corr(both.fai_mean), len(both)))

x, y = d.ndci_nir_mean, d.ndci_re_mean
sl, ic = np.polyfit(x, y, 1)
print('\nNDCI red-edge vs NIR-substitute on identical S2 pixels: slope %.2f, intercept %.3f, r = %.3f, mean offset (RE - NIR) = %.3f' % (sl, ic, x.corr(y), (y - x).mean()))

d['bl_fai'] = d.fai_mean_s2 >= THR
d['bl_re'] = d.bl_fai & (d.ndci_re_mean > 0)
d['bl_nir'] = d.bl_fai & (d.ndci_nir_mean > 0)
ann = d.groupby('year').agg(valid=('bl_fai', 'size'), fai_only=('bl_fai', 'sum'), fai_and_ndci_re=('bl_re', 'sum'), fai_and_ndci_nir=('bl_nir', 'sum'))
for c in ['fai_only', 'fai_and_ndci_re', 'fai_and_ndci_nir']: ann[c + '_%'] = 100 * ann[c] / ann.valid
print('\nAnnual detection frequency, S2-only, valid-FAI denominator:\n', ann.round(1).to_string())
for c in ['fai_only_%', 'fai_and_ndci_re_%', 'fai_and_ndci_nir_%']:
    for lo in (2015, 2018):
        s = ann.loc[lo:, c]; t, p, sen = mk(s); print(f'{c:22s} {lo}-2024: tau {t:.2f} p {p:.3f} Sen {sen:+.2f} pp/yr')
fl = d[d.bl_fai]
print('\nAmong FAI-flagged S2 pool-weeks: NDCI_RE>0 in %.1f%%, NDCI_NIR>0 in %.1f%%, disagree in %.1f%%' % (
    100 * (fl.ndci_re_mean > 0).mean(), 100 * (fl.ndci_nir_mean > 0).mean(), 100 * ((fl.ndci_re_mean > 0) != (fl.ndci_nir_mean > 0)).mean()))
ann.to_csv('ndci_same_image_annual.csv')
