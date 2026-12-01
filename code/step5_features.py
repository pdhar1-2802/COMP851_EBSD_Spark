#!/usr/bin/env python3
# =============================================================================
#  step5_features.py  --  COMP 851, Stage A input: the per-point feature table
#
#  One row per austenite point inside a kept grain (with defined KAM, GROD and
#  pattern quality). Features planned for k-means (proposal Sec. 7.1), minus
#  the Schmid factor (pending the absolute-orientation check):
#
#    kam_deg      short-range misorientation (from the store)
#    grod_deg     misorientation to the grain mean (from the store)
#    gos_deg      grain orientation spread of the point's grain (grains table)
#    log_ecd      log10 grain size in um (grains table)
#    d_gb_norm    distance to the nearest OTHER grain / grain size (computed here)
#    bc_pct       band contrast, percentile rank within its map (computed here)
#    mad_pct      mean angular deviation, percentile rank within its map (here)
#  plus, kept for analysis but not a default clustering feature (D22):
#    d_un_um      distance to the nearest unindexed point, um (computed here)
#  and flags: edge_grain (grain touches the map border), gb_capped (> 10 rings)
#
#  HOW (each piece is logged to step5_catalogue.csv for the final report):
#   1. map-geometry distances: groupBy(scan_id).applyInPandas -- a whole map is
#      needed (neighbourhood operation), no native Spark equivalent (as in F3)
#   2. grain properties and step size: broadcast joins (small lookup tables)
#   3. within-map percentile ranks: window function percent_rank() partitioned
#      by map -- native Spark, no Python
#   4. feature correlations: MLlib Correlation -- each partition sums products,
#      partial sums are combined (MapReduce with a combiner)
#   5. checks: row count vs an independent count, NaN guard (D18), ranges
#
#  USAGE
#    python step5_features.py --store /content/store --out /content/features
#    then copy /content/features to Drive (see printed hint)
#    --only SCAN [SCAN ...] to develop on a few maps
# =============================================================================
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from step3_queries import Measured, mb, start_spark

GB_CAP = 11             # rings: distances beyond 10 rings are stored as 11 and flagged
UN_CAP = 50             # rings: distance to an unindexed point capped (never NaN, D18)
UDF_IN = ["scan_id", "tile_id", "ix", "iy", "phase", "is_austenite", "grain_id",
          "kam_deg", "grod_deg", "band_contrast", "mean_angular_deviation"]
UDF_SCHEMA = ("scan_id string, tile_id int, ix int, iy int, grain_id int, kam_deg double, grod_deg double, "
              "band_contrast double, mad double, gb_rings double, un_rings double")
FEATURES = ["kam_deg", "grod_deg", "gos_deg", "log_ecd", "d_gb_norm", "bc_pct", "mad_pct"]


def geometry_for_map(pdf):
    """One map in; one row per usable grain pixel out, with two distances:
    gb_rings  chessboard rings to the nearest pixel of ANOTHER grain, measured
              through unresolved points (same rule as F3: a patch hiding a
              boundary must not make a pixel look deep inside its grain)
    un_rings  chessboard rings to the nearest unindexed point"""
    import numpy as np
    from scipy import ndimage as ndi

    nx, ny = int(pdf["ix"].max()) + 1, int(pdf["iy"].max()) + 1
    idx = pdf["iy"].to_numpy(np.int64) * nx + pdf["ix"].to_numpy(np.int64)

    def grid(col, fill, dtype):
        a = np.full(nx * ny, fill, dtype)
        a[idx] = pdf[col].to_numpy(dtype=dtype, na_value=fill) if dtype == float else pdf[col].to_numpy(dtype)
        return a.reshape(ny, nx)

    phase = grid("phase", -99, np.int16)
    aus = grid("is_austenite", False, bool)
    lab = grid("grain_id", -1, np.int64)
    L = np.where(aus, lab, -2)
    unidx = phase == 0
    r_un = (ndi.distance_transform_cdt(~unidx, metric="chessboard").astype(float)
            if unidx.any() else np.full((ny, nx), float(UN_CAP)))
    r_un = np.minimum(r_un, UN_CAP)

    gb = np.full((ny, nx), np.nan)
    for g, sl in enumerate(ndi.find_objects(lab + 1)):
        if sl is None:
            continue
        Y0, Y1 = max(sl[0].start - GB_CAP, 0), min(sl[0].stop + GB_CAP, ny)
        X0, X1 = max(sl[1].start - GB_CAP, 0), min(sl[1].stop + GB_CAP, nx)
        sub = L[Y0:Y1, X0:X1]
        own = sub == g
        oth = (sub != g) & (sub != -2)
        dk = (ndi.distance_transform_cdt(~oth, metric="chessboard")[own].astype(float)
              if oth.any() else np.full(int(own.sum()), float(GB_CAP)))
        gb[Y0:Y1, X0:X1][own] = np.minimum(dk, GB_CAP)

    out = pdf[["scan_id", "tile_id", "ix", "iy", "grain_id", "kam_deg", "grod_deg",
               "band_contrast", "mean_angular_deviation"]].rename(columns={"mean_angular_deviation": "mad"})
    out = out.astype({"tile_id": "int32", "ix": "int32", "iy": "int32", "grain_id": "int32",
                      "kam_deg": "float64", "grod_deg": "float64", "band_contrast": "float64", "mad": "float64"})
    iy, ix = pdf["iy"].to_numpy(np.int64), pdf["ix"].to_numpy(np.int64)
    out["gb_rings"] = gb[iy, ix]
    out["un_rings"] = r_un[iy, ix]
    keep = (out.grain_id >= 0) & np.isfinite(out[["kam_deg", "grod_deg", "band_contrast", "mad", "gb_rings"]]).all(axis=1)
    return out[keep].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True, help="local folder for the feature table, e.g. /content/features")
    ap.add_argument("--report", default=None, help="folder for csv summaries (default: <out>_report)")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    store, out = Path(a.store), Path(a.out)
    rep = Path(a.report) if a.report else Path(str(out) + "_report")
    rep.mkdir(parents=True, exist_ok=True)
    spark = start_spark(a.workers, 16)
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.stat import Correlation
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    vt = pd.read_csv(store / "validation_table.csv")
    vt["scan_id"] = vt.scan_id.astype(str)
    pts = spark.read.parquet(str(store / "points"))
    grs = spark.read.parquet(str(store / "grains"))
    if a.only:
        pts = pts.where(F.col("scan_id").isin(a.only))
        grs = grs.where(F.col("scan_id").isin(a.only))
        vt = vt[vt.scan_id.isin(a.only)]
    step = spark.createDataFrame(vt[["scan_id", "step_um"]].astype({"step_um": float}))
    print(f"Spark {spark.version}, local[{a.workers}]; {len(vt)} maps -> {out}")
    catalogue, t0 = [], time.perf_counter()

    def cat(task, pattern, key, how, api, why):
        catalogue.append({"task": task, "pattern": pattern, "key": key, "how": how, "api": api, "why": why})

    # ---- 1-3: build and write the feature table --------------------------------
    geo = pts.select(*UDF_IN).groupBy("scan_id").applyInPandas(geometry_for_map, UDF_SCHEMA)
    w_bc = Window.partitionBy("scan_id").orderBy("band_contrast")
    w_mad = Window.partitionBy("scan_id").orderBy("mad")
    feat = (geo
            .join(F.broadcast(grs.select("scan_id", "grain_id", "gos_deg", "ecd_um",
                                         F.col("touches_edge").alias("edge_grain"))), ["scan_id", "grain_id"])
            .join(F.broadcast(step), "scan_id")
            .withColumn("bc_pct", F.percent_rank().over(w_bc))
            .withColumn("mad_pct", F.percent_rank().over(w_mad))
            .withColumn("log_ecd", F.log10("ecd_um"))
            .withColumn("d_gb_norm", F.col("gb_rings") * F.col("step_um") / F.col("ecd_um"))
            .withColumn("d_un_um", F.col("un_rings") * F.col("step_um"))
            .withColumn("gb_capped", F.col("gb_rings") >= GB_CAP)
            .select("scan_id", "tile_id", "ix", "iy", "grain_id", *FEATURES, "d_un_um", "edge_grain", "gb_capped",
                    "step_um", "ecd_um"))
    m = Measured(spark, "s5-build")
    m.run(lambda: feat.write.mode("overwrite").partitionBy("scan_id").parquet(str(out)))
    print(f"  feature table written in {m.wall:.1f} s; shuffled {mb(m.stats['shuffle_write_bytes'])} MiB "
          f"({m.stats['stages']} stages, {m.stats['num_tasks']} tasks)")
    cat("map geometry distances", "map over groups (no reduce)", "scan_id",
        "each map sent whole to one Python worker; distances by distance transform",
        "groupBy().applyInPandas", "neighbourhood operation; no native equivalent")
    cat("grain size, GOS, edge flag, step size", "join", "(scan_id, grain_id) / scan_id",
        "small tables copied to every task", "broadcast hash join", "avoids shuffling the large table")
    cat("within-map percentile ranks", "window (sort within group)", "scan_id",
        "rows partitioned by map, sorted, ranked", "Window + percent_rank()", "native, no Python; removes exposure differences between maps (D6)")

    # ---- 5: checks against independent numbers ---------------------------------
    f = spark.read.parquet(str(out))
    expected = (pts.where((F.col("grain_id") >= 0) & F.col("kam_deg").isNotNull() & F.col("grod_deg").isNotNull()
                          & F.col("band_contrast").isNotNull() & F.col("mean_angular_deviation").isNotNull()
                          & ~F.isnan("band_contrast") & ~F.isnan("mean_angular_deviation")).count())
    n = f.count()
    nan = f.agg(*[F.sum((F.isnan(c) | F.col(c).isNull()).cast("long")).alias(c) for c in FEATURES + ["d_un_um"]]
                ).collect()[0].asDict()
    rng = f.agg(F.min("bc_pct"), F.max("bc_pct"), F.min("mad_pct"), F.max("mad_pct"), F.min("d_gb_norm"),
                F.avg(F.col("gb_capped").cast("double")), F.avg(F.col("edge_grain").cast("double"))).collect()[0]
    n_maps = f.select("scan_id").distinct().count()
    ok = n == expected and sum(nan.values()) == 0 and 0 <= rng[0] and rng[1] <= 1 and 0 <= rng[2] and rng[3] <= 1 \
        and n_maps == len(vt)
    print(f"  rows {n:,} (independent count {expected:,}) in {n_maps} maps; NaN/NULL in features: {sum(nan.values())}")
    print(f"  bc_pct {rng[0]:.3f}-{rng[1]:.3f}, mad_pct {rng[2]:.3f}-{rng[3]:.3f}, min d_gb_norm {rng[4]:.3f}; "
          f"capped (>10 rings) {100 * rng[5]:.2f}% of rows; edge grains {100 * rng[6]:.1f}% of rows")

    d = f.select(*FEATURES, "d_un_um").describe().toPandas().set_index("summary").T.apply(pd.to_numeric)
    d.to_csv(rep / "step5_describe.csv")
    print("  feature summary:\n    " + d.to_string(float_format=lambda v: f"{v:.4g}").replace("\n", "\n    "))

    # ---- 4: correlations (MLlib; MapReduce with a combiner underneath) -------------
    vec = VectorAssembler(inputCols=FEATURES, outputCol="v").transform(f.select(*FEATURES))
    m2 = Measured(spark, "s5-corr")
    C = m2.run(lambda: Correlation.corr(vec, "v", "pearson").head()[0].toArray())
    cm = pd.DataFrame(C, index=FEATURES, columns=FEATURES)
    cm.to_csv(rep / "step5_correlation.csv")
    print(f"  Pearson correlations over {n:,} points ({m2.wall:.1f} s):\n    "
          + cm.round(2).to_string().replace("\n", "\n    "))
    high = [(i, j, cm.loc[i, j]) for k, i in enumerate(FEATURES) for j in FEATURES[k + 1:] if abs(cm.loc[i, j]) >= 0.7]
    print("  strongly correlated pairs (|r| >= 0.7): "
          + (", ".join(f"{i}-{j} {r:+.2f}" for i, j, r in high) if high else "none"))
    cat("feature correlation matrix", "MapReduce with combiner", "-",
        "each partition sums x, x^2 and cross-products; partial sums merged", "MLlib Correlation (treeAggregate)",
        "one pass over 18 M rows; only 8x8 partial sums move")

    pd.DataFrame(catalogue).to_csv(rep / "step5_catalogue.csv", index=False)
    log = rep / "step5_runs.csv"
    row = pd.DataFrame([{"timestamp": datetime.now().isoformat(timespec="seconds"), "maps": len(vt), "rows": n,
                         "build_s": round(m.wall, 1), "total_s": round(time.perf_counter() - t0, 1),
                         "verdict": "PASS" if ok else "CHECK"}])
    (pd.concat([pd.read_csv(log), row]) if log.exists() else row).to_csv(log, index=False)
    spark.stop()
    print(f"  --> step 5: {'PASS' if ok else 'CHECK'}")
    print(f"  summaries in {rep}; copy the table to Drive with:  !cp -r {out} <Drive folder>")


if __name__ == "__main__":
    main()
