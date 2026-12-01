# Data (not included)

The data belong to the NSF ERC HAMMER project and are not in this repository.

## What the scripts expect

| Input | Description | Used by |
|---|---|---|
| `H5DIR/` | 41 EBSD maps in Oxford Instruments H5OINA (HDF5) format, one per rolling condition plus the as-received plate | `phase1_inventory.py`, `phase1_convert.py` |
| `STORE/points/scan_id=…/tile_id=…/` | Hive-partitioned Parquet store written by `phase1_convert.py` (41 maps × 12 tiles = 492 partitions; 18 columns per point) | Steps 3–5 |
| `STORE/grains/`, `STORE/validation_table.csv` | One row per grain (135,453 grains) and one row per map with the validation-gate results | Steps 3–7 |
| `FEATURES/` | Per-point feature table written by `step5_features.py` (17.8 M rows) | Steps 6–11 |
| `conditions.csv` | One row per map: schedule, temperature, nominal and actual reduction, equivalent strain, and measured properties (YS, UTS, uniform elongation, elongation at break, hardness) | Steps 7–8 |

## Point columns (Parquet store)

`scan_id`, `tile_id` (partition keys), pixel indices `ix`, `iy`, position `x_um`, `y_um`, phase id `phase`, `is_austenite`, orientation `euler1–3`, `kam_deg`, `grain_id`, `grod_deg`, and the pattern-quality channels stored in the file (e.g. band contrast, band slope, mean angular deviation). Undefined values are stored as NULL.

## Map naming

`<schedule>_<nominal reduction %>_<temperature °C>`, e.g. `3-3_30_1000` = symmetric rolling (3:3), 30% nominal reduction, 1000 °C; `4-2_…` = differential-speed rolling; `AR` = as-received plate.
