# Paste into a new cell of ohio_sensor_ndci_check.ipynb AFTER the config and function cells have run.
# Purpose: find out how the panel's n_obs can exceed the true scene count. It counts scenes for one pool-week three ways and
# prints the panel's own n_obs next to them. The hypothesis it tests is that the original pipeline applied filterBounds(geom)
# AFTER .map() (which can drop the image footprint, so every scene in the season passes the spatial filter), instead of on the raw collection.
import ee
rows = [('Emsworth', 2018, 30), ('Emsworth', 2021, 30), ('Markland', 2018, 30)]          # 2021 should agree with the panel, 2018 should not
for pool, yr, wk in rows:
    r = next(r for r in POOL_ROWS if r[0] == pool); geom = pool_geometry(r)
    W = WINDOWS[(WINDOWS.year == yr) & (WINDOWS.week == wk)].iloc[0]; ws, we = str(W.week_start), str(W.week_end)
    raw = ee.ImageCollection('NASA/HLS/HLSL30/v002').merge(ee.ImageCollection('NASA/HLS/HLSS30/v002'))
    season = raw.filterDate(f'{yr}-06-01', f'{yr}-10-31').filterBounds(ee.Geometry.Rectangle([-89.5, 36.8, -79.5, 41.0]))
    mapped = season.map(clear_mask).map(lambda i: i.updateMask(water))                   # as in the original research notebook
    a = raw.filterDate(ws, we).filterBounds(geom).size().getInfo()                        # true count: bounds on the raw scenes
    b = mapped.filterDate(ws, we).filterBounds(geom).size().getInfo()                     # original order: bounds after .map()
    c = mapped.filterDate(ws, we).size().getInfo()                                        # no spatial filter at all (whole corridor)
    pn = _panel[(_panel.pool == pool) & (_panel.year == yr) & (_panel.week == wk)].n_obs.iloc[0]
    print(f'{pool} {yr} wk{wk}: true={a}  bounds-after-map={b}  corridor-wide={c}  panel n_obs={pn}')
# Reading the result: if "bounds-after-map" equals the panel n_obs (and exceeds "true") in 2018 but not 2021, the cause is the order
# of map() and filterBounds() in the original pipeline. If it matches "corridor-wide", the spatial filter was not applied at all.
# If neither matches, tell me the three numbers and I will look further.
