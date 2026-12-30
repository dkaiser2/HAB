# Tennessee: test whether the original pipeline used the Guntersville Backwater Dike point instead of Guntersville Dam.
# Paste into NEW cells of tennessee_scene_audit.ipynb (re-download the updated notebook first). Run the CONFIG and SETUP cells first,
# but NOT the last cell. Cell 1 launches 2 pools x 2 years = 2 Earth Engine tasks; cell 2 runs after they COMPLETE.

# ---- CELL 1: launch the test exports ----
import glob, pandas as pd
src = glob.glob('/content/drive/MyDrive/**/pools_tennessee.csv', recursive=True)[0]
g = pd.read_csv(src)
ALT = (-86.295719, 34.346719)                               # NID "Guntersville Dam - Guntersville Backwater Dike" (lon, lat)
g.loc[g.pool == 'guntersville', ['ds_lon', 'ds_lat']] = ALT     # Guntersville pool: downstream end = Guntersville Dam
g.loc[g.pool == 'wheeler',      ['us_lon', 'us_lat']] = ALT     # Wheeler pool: upstream end = Guntersville Dam
test = src.replace('pools_tennessee.csv', 'pools_tennessee_gtest.csv'); g.to_csv(test, index=False)
GEOMETRY_FILE, ONLY_POOLS, EXPORT_TAG, YEARS = test, ['guntersville', 'wheeler'], 'gtest', [2018, 2022]
TASKS = run_export()

# ---- CELL 2: after both tasks show COMPLETED ----
fs = glob.glob('/content/drive/MyDrive/**/tennessee_gtest_20*.csv', recursive=True)
t = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(['pool', 'year', 'week']).merge(panel[['pool', 'year', 'week', 'fai_mean']], on=['pool', 'year', 'week'])
t = t[t.fai_mean.notna() & t.fai_mean_panel_repro.notna()]
print(t.groupby('pool').apply(lambda x: pd.Series({'n': len(x), 'corr': x.fai_mean.corr(x.fai_mean_panel_repro), 'max_diff': (x.fai_mean - x.fai_mean_panel_repro).abs().max()}), include_groups=False).round(4))
# corr 1.0000 for both pools => the dike point is what the original pipeline used.
