#!/usr/bin/env python3
# =============================================================================
#  step3_queries.py  --  COMP 851, Phase 1, Step 3
#  First Spark queries over the Parquet store written by phase1_convert.py
#
#  Nothing here recomputes crystallography. Every query reads the store and
#  checks its answer against a number that already exists and was produced by
#  a different route (validation_table.csv, the grains table, or pyarrow +
#  numpy). A Spark result counts only if it agrees with that reference.
#
#  PARTS  (run any subset with --parts)
#    a  row counts per map and per tile vs the grid geometry; NaN guard (D18)
#    b  partition pruning and column pruning: physical plan + files, bytes,
#       rows actually read, for four queries of decreasing scope
#    c  per-map mean KAM, mean GROD and GOS reproduced in Spark; GOS rebuilt
#       from pixels with a groupBy (the first query that needs a SHUFFLE)
#    d  approxQuantile (Greenwald-Khanna) vs exact quantiles, several
#       relativeError settings; error measured in RANK, which is what GK bounds
#    e  unresolved fraction (D17) per map and per tile, split into
#       unindexed (phase 0) and indexed-as-another-phase
#    f  (v1.1) are unresolved points missing at random? F1 tiles within each
#       map; F2 pixel rings around unresolved points vs ordinary grain
#       boundaries, via groupBy(scan_id).applyInPandas. Run with --parts f
#    f3 (v1.2) within-grain test: same grain, same distance from the next grain,
#       touching vs far from unindexed points (local); size-matched GOS of grains
#       touching vs not touching them (grain-level). Run with --parts f3
#
#  OUTPUTS  (in --out, default <store>/../step3_out)
#    a_counts_by_tile.csv   b_pruning.csv  b_plans.txt
#    c_features_vs_single_node.csv        c_grains_vs_store.csv
#    d_quantiles.csv        e_unresolved_by_tile.csv  e_unresolved_by_map.csv
#    e_phase_counts.csv     (points per phase id per map, named from inventory.csv)
#    f1_tiles.csv  f1_within_map.csv  f2_rings_by_tile.csv  f2_rings.csv
#    f2_ratios_by_map.csv  f2_summary.csv
#    step3_runs.csv         (one row per part per run: wall time, verdict)
#
#  USAGE
#    python step3_queries.py --store STORE --only 4-2_30_1000 AR   # develop
#    python step3_queries.py --store STORE                         # all 41
#    python step3_queries.py --store STORE --parts b d             # subset
# =============================================================================

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import statistics
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

TILES_X, TILES_Y = 4, 3                 # must match phase1_convert.CFG
FLOAT_COLS = ["x_um", "y_um", "euler1", "euler2", "euler3", "kam_deg", "grod_deg",
              "band_contrast", "band_slope", "pattern_quality",
              "mean_angular_deviation", "bands", "error"]
TOL_DEG = 1e-4      # float64 (single node) vs float32 (store): ~1e-6 deg expected
TOL_PCT = 6e-4      # validation_table stores percentages rounded to 3 decimals


# ---------------------------------------------------------------------------
# Spark helpers
# ---------------------------------------------------------------------------
def start_spark(workers, shuffle_partitions):
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master(f"local[{workers}]").appName("step3-queries")
             .config("spark.driver.memory", "4g")
             .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.ui.enabled", "true")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


class Measured:
    """Run one Spark action under a job group, then read what Spark itself
    recorded about it from its monitoring REST API (the data the Spark UI shows):

      from the SQL scan node   files read, size of files read, partitions read,
                               rows output by the scan, scan time
      from the stages          rows read, bytes shuffled, number of tasks

    Stage-level inputBytes is deliberately NOT used: tested on this store's
    layout it under-counts Parquet reads by ~150x (0.24 MiB reported for a
    37 MiB scan), because the per-task byte counter misses most files when one
    task reads several. The scan-node metrics above are correct.

    If the REST API is unreachable, the wall time is still recorded and the
    other fields are None."""

    STAGE_KEYS = ("input_records", "shuffle_write_bytes", "shuffle_write_records", "num_tasks", "stages")
    SCAN_KEYS = ("files_read", "file_bytes_read", "partitions_read", "scan_rows", "scan_time_s")

    def __init__(self, spark, label):
        self.spark, self.label = spark, label
        self.sc = spark.sparkContext
        self.group = f"step3-{label}-{time.time_ns()}"

    def run(self, action):
        self.sc.setJobGroup(self.group, self.label)
        t = time.perf_counter()
        out = action()
        self.wall = time.perf_counter() - t
        self.sc.setJobGroup("", "")
        try:
            self.stats = self._collect()
        except Exception as e:                       # monitoring must never kill a run
            print(f"      (metrics unavailable: {type(e).__name__}: {e})")
            self.stats = {k: None for k in self.STAGE_KEYS + self.SCAN_KEYS}
        return out

    def _get(self, path):
        with urllib.request.urlopen(f"{self.sc.uiWebUrl}/api/v1/applications/"
                                    f"{self.sc.applicationId}{path}", timeout=10) as r:
            return json.loads(r.read())

    def _collect(self):
        tr = self.sc.statusTracker()
        jobs = set(tr.getJobIdsForGroup(self.group))
        stages = sorted({s for j in jobs if tr.getJobInfo(j) for s in tr.getJobInfo(j).stageIds})
        s = dict.fromkeys(self.STAGE_KEYS, 0) | dict.fromkeys(self.SCAN_KEYS, 0)
        s["stages"] = len(stages)
        for sid in stages:
            for _ in range(40):                      # the listener can lag behind the job
                a = self._get(f"/stages/{sid}")[0]
                if a.get("status") in ("COMPLETE", "SKIPPED"):
                    break
                time.sleep(0.25)
            if a.get("status") == "SKIPPED":         # output reused from an earlier job
                continue
            s["input_records"] += int(a.get("inputRecords", 0))
            s["shuffle_write_bytes"] += int(a.get("shuffleWriteBytes", 0))
            s["shuffle_write_records"] += int(a.get("shuffleWriteRecords", 0))
            s["num_tasks"] += int(a.get("numTasks", 0))
        found = False
        for _ in range(40):
            for e in self._get("/sql?details=true&planDescription=false"):
                ids = set(e.get("successJobIds", [])) | set(e.get("failedJobIds", [])) \
                    | set(e.get("runningJobIds", []))
                if not ids & jobs:
                    continue
                found = True
                for n in e.get("nodes", []):
                    if not n.get("nodeName", "").startswith("Scan"):
                        continue
                    mt = {x["name"]: x["value"] for x in n.get("metrics", [])}
                    s["files_read"] += _num(mt.get("number of files read"))
                    s["file_bytes_read"] += _bytes(mt.get("size of files read"))
                    s["partitions_read"] += _num(mt.get("number of partitions read"))
                    s["scan_rows"] += _num(mt.get("number of output rows"))
                    s["scan_time_s"] += _seconds(mt.get("scan time"))
            if found:
                break
            time.sleep(0.25)
        if not found:
            for k in self.SCAN_KEYS:
                s[k] = None
        return s


def _total_line(v):
    """SQL metric strings are either '1,234' or 'total (min, med, max ...)\n<total> (...)'."""
    v = str(v or "0")
    return v.split("\n")[1].split(" (")[0] if "\n" in v else v


def _num(v):
    return int(float(_total_line(v).replace(",", "") or 0))


def _bytes(v):
    num, _, unit = _total_line(v).strip().partition(" ")
    f = {"B": 1, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "TiB": 2**40}.get(unit.strip(), 1)
    return int(float(num.replace(",", "")) * f)


def _seconds(v):
    num, _, unit = _total_line(v).strip().partition(" ")
    f = {"ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0}.get(unit.strip(), 1e-3)
    return float(num.replace(",", "")) * f


def plan_text(df, mode="formatted"):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(mode)
    return buf.getvalue()


def scan_lines(plan):
    keys = ("PartitionFilters", "PushedFilters", "ReadSchema", "Location")
    return [ln.strip() for ln in plan.splitlines() if ln.strip().startswith(keys)]


def mb(x):
    return None if x is None else round(x / 2**20, 3)


# ---------------------------------------------------------------------------
# reference numbers that do NOT come from Spark
# ---------------------------------------------------------------------------
def expected_tile_counts(nx, ny):
    """Rows per tile from the grid alone, same formula as phase1_convert."""
    cx = np.bincount((np.arange(nx) * TILES_X) // nx, minlength=TILES_X)
    cy = np.bincount((np.arange(ny) * TILES_Y) // ny, minlength=TILES_Y)
    return {ty * TILES_X + tx: int(cy[ty] * cx[tx]) for ty in range(TILES_Y) for tx in range(TILES_X)}


def footer_bytes(store, scans, tiles, columns):
    """Compressed bytes of the chosen columns, summed from the Parquet footers
    of the files a query needs. Independent of Spark: pure file metadata."""
    import pyarrow.parquet as pq
    n_files, total, col_bytes = 0, 0, 0
    for sid in scans:
        for t in tiles:
            for f in (store / "points" / f"scan_id={sid}" / f"tile_id={t}").glob("*.parquet"):
                n_files += 1
                total += f.stat().st_size
                md = pq.ParquetFile(f).metadata
                names = [md.schema.column(i).name for i in range(md.num_columns)]
                for rg in range(md.num_row_groups):
                    for i, nm in enumerate(names):
                        if columns is None or nm in columns:
                            col_bytes += md.row_group(rg).column(i).total_compressed_size
    return n_files, total, col_bytes


# ---------------------------------------------------------------------------
# PART A  counts and integrity
# ---------------------------------------------------------------------------
def part_a(spark, pts, vt, out, log):
    from pyspark.sql import functions as F
    m = Measured(spark, "a-counts")
    got = m.run(lambda: pts.groupBy("scan_id", "tile_id").count().toPandas())

    rows = []
    for _, r in vt.iterrows():
        exp = expected_tile_counts(int(r["nx"]), int(r["ny"]))
        for t, e in exp.items():
            g = got[(got.scan_id == r["scan_id"]) & (got.tile_id == t)]["count"]
            rows.append({"scan_id": r["scan_id"], "tile_id": t, "rows_expected": e,
                         "rows_spark": int(g.iloc[0]) if len(g) else 0})
    tab = pd.DataFrame(rows)
    tab["match"] = tab.rows_expected == tab.rows_spark
    tab.to_csv(out / "a_counts_by_tile.csv", index=False)

    per_map = tab.groupby("scan_id")[["rows_expected", "rows_spark"]].sum()
    vt_n = vt.set_index("scan_id")["n_points"]
    map_ok = bool((per_map.rows_spark == vt_n.reindex(per_map.index)).all())
    extra = sorted(set(got.scan_id) - set(vt.scan_id))
    total = int(got["count"].sum())

    # D18 guard: undefined values must be NULL. A single NaN poisons an average.
    t = time.perf_counter()
    nan_row = pts.agg(*[F.sum(F.isnan(c).cast("long")).alias(c) for c in FLOAT_COLS if c in pts.columns]
                      ).collect()[0].asDict()
    null_row = pts.agg(*[F.sum(F.col(c).isNull().cast("long")).alias(c) for c in ("kam_deg", "grod_deg")]
                       ).collect()[0].asDict()
    t_guard = time.perf_counter() - t
    n_nan = sum(v or 0 for v in nan_row.values())

    ok = bool(tab.match.all()) and map_ok and not extra and n_nan == 0
    print(f"  rows in store         {total:,}   (validation_table: {int(vt_n.sum()):,})")
    print(f"  per-map totals        {'all match' if map_ok else 'MISMATCH'} ({len(per_map)} maps)")
    print(f"  per-tile counts       {int(tab.match.sum())}/{len(tab)} tiles match the grid geometry")
    if extra:
        print(f"  maps in store but not in validation_table: {extra}")
    print(f"  NaN values            {n_nan}  (must be 0; D18)" + ("" if n_nan == 0 else f"  {nan_row}"))
    print(f"  NULL kam_deg / grod_deg   {null_row['kam_deg']:,} / {null_row['grod_deg']:,}  "
          "(non-austenite + isolated pixels / pixels outside kept grains)")
    print(f"  wall {m.wall:.1f} s counts + {t_guard:.1f} s guard; {m.stats['files_read']} files, "
          f"{m.stats['num_tasks']} tasks")
    log("a", m.wall + t_guard, ok, f"{total} rows; {int(tab.match.sum())}/{len(tab)} tiles; NaN {n_nan}")


# ---------------------------------------------------------------------------
# PART B  partition and column pruning
# ---------------------------------------------------------------------------
def part_b(spark, pts_fn, vt, store, out, log, repeats):
    """pts_fn() returns a FRESH DataFrame over the store. Re-running the same
    DataFrame object lets Spark reuse its earlier shuffle output (stages show
    as SKIPPED), which would make repeat timings meaningless."""
    from pyspark.sql import functions as F
    scans = sorted(vt.scan_id)
    cand = vt[vt.step_um == 3.0]                     # example map: first 3.0 um map
    one = str((cand if len(cand) else vt).sort_values("scan_id").scan_id.iloc[0])
    data_cols = [c for c in pts_fn().columns if c not in ("scan_id", "tile_id")]

    queries = [
        ("Q1 full scan: row hash over every column, every map",
         lambda p: p.agg(F.bit_xor(F.xxhash64(*data_cols))), scans, range(12), None),
        ("Q2 column pruning: mean KAM, every map",
         lambda p: p.agg(F.avg("kam_deg")), scans, range(12), ["kam_deg"]),
        (f"Q3 + partition pruning: mean KAM, scan_id = {one}",
         lambda p: p.where(F.col("scan_id") == one).agg(F.avg("kam_deg")), [one], range(12), ["kam_deg"]),
        (f"Q4 + finer pruning: mean KAM, {one}, tile_id = 5",
         lambda p: p.where((F.col("scan_id") == one) & (F.col("tile_id") == 5)).agg(F.avg("kam_deg")),
         [one], [5], ["kam_deg"]),
    ]
    rows, plans = [], []
    for label, build, q_scans, q_tiles, cols in queries:
        plan = plan_text(build(pts_fn()))
        plans.append(f"{'=' * 90}\n{label}\n{'=' * 90}\n{plan}")
        walls, scans_t, stats = [], [], None
        for i in range(repeats):
            m = Measured(spark, f"b{i}")
            df = build(pts_fn())
            m.run(lambda: df.collect())
            walls.append(m.wall)
            scans_t.append(m.stats["scan_time_s"])
            stats = stats or m.stats
        n_files, file_bytes, col_bytes = footer_bytes(store, q_scans, q_tiles, cols)
        rs = next((ln for ln in scan_lines(plan) if ln.startswith("ReadSchema")), "")
        rows.append({
            "query": label,
            "partition_filters": next((ln for ln in scan_lines(plan) if ln.startswith("PartitionFilters")), ""),
            "read_schema": rs,
            "read_columns": rs.count(":") - 1 if rs else None,
            "files_on_disk_needed": n_files,
            "files_read_spark": stats["files_read"],
            "file_mib_read_spark": mb(stats["file_bytes_read"]),
            "rows_read_spark": stats["scan_rows"],
            "column_mib_needed_footers": mb(col_bytes),
            "tasks": stats["num_tasks"],
            "scan_time_median_s": None if None in scans_t else round(statistics.median(scans_t), 3),
            "wall_first_s": round(walls[0], 2),
            "wall_median_rest_s": round(statistics.median(walls[1:] or walls), 2),
        })
    tab = pd.DataFrame(rows)
    base = tab.column_mib_needed_footers.iloc[0]
    tab["column_bytes_vs_full_scan"] = (tab.column_mib_needed_footers / base).round(5)
    tab.to_csv(out / "b_pruning.csv", index=False)
    (out / "b_plans.txt").write_text("\n".join(plans))

    for _, r in tab.iterrows():
        print(f"  {r['query']}")
        for k in ("partition_filters", "read_schema"):
            if r[k]:
                print(f"      {r[k][:140]}")
        print(f"      files {r['files_read_spark']} read / {r['files_on_disk_needed']} expected   "
              f"rows {r['rows_read_spark']:,}   column data {r['column_mib_needed_footers']} MiB "
              f"({r['column_bytes_vs_full_scan']:.4f} of Q1)   scan time {r['scan_time_median_s']} s   "
              f"wall {r['wall_median_rest_s']} s")
    col = tab.column_mib_needed_footers.tolist()
    ok = (bool((tab.files_read_spark == tab.files_on_disk_needed).all())
          and all(x > y for x, y in zip(col, col[1:]))
          and all(n == 1 for n in tab.read_columns.iloc[1:]))
    log("b", float(tab.wall_median_rest_s.sum()), ok,
        "column MiB " + " > ".join(str(x) for x in col) + "; files " +
        " / ".join(str(x) for x in tab.files_read_spark))


# ---------------------------------------------------------------------------
# PART C  per-map features reproduced in Spark
# ---------------------------------------------------------------------------
def part_c(spark, pts, grs, vt, out, log):
    from pyspark.sql import functions as F

    # (1) pixel means: KAM over austenite, GROD over pixels in kept grains.
    #     NULLs are skipped by avg(), which is exactly nanmean() -- D18 at work.
    m1 = Measured(spark, "c-pixel-means")
    pix = m1.run(lambda: pts.groupBy("scan_id").agg(
        F.avg(F.when(F.col("is_austenite"), F.col("kam_deg"))).alias("mean_kam_spark"),
        F.avg("grod_deg").alias("mean_grod_spark")).toPandas())

    # (2) GOS rebuilt from pixels. A grain spans several tiles, i.e. several
    #     partitions, so its pixels must be brought together: groupBy on
    #     (scan_id, grain_id) forces a SHUFFLE. First query that moves data.
    #     Spark does not ship the pixels: each task first reduces its own
    #     pixels to one (sum, count) per grain it holds, and only those partial
    #     results cross the shuffle. Shuffled rows ~ grains x tiles they touch.
    per_grain = (pts.where(F.col("grain_id") >= 0)
                 .groupBy("scan_id", "grain_id")
                 .agg(F.avg("grod_deg").alias("gos"), F.count(F.lit(1)).alias("n_px")))
    m2 = Measured(spark, "c-gos-shuffle")
    gos = m2.run(lambda: per_grain.groupBy("scan_id").agg(
        (F.sum(F.col("gos") * F.col("n_px")) / F.sum("n_px")).alias("gos_area_spark"),
        F.avg("gos").alias("gos_count_spark"),
        F.count(F.lit(1)).alias("n_grains_spark")).toPandas())

    # (3) the same grains against the grains table, grain by grain
    m3 = Measured(spark, "c-grain-join")
    gj = m3.run(lambda: per_grain.join(grs.select("scan_id", "grain_id", "gos_deg", F.col("n_px").alias("n_px_store")),
                                       ["scan_id", "grain_id"], "full_outer")
                .groupBy("scan_id").agg(
                    F.count(F.lit(1)).alias("grains"),
                    F.sum((F.col("gos").isNull() | F.col("gos_deg").isNull()).cast("int")).alias("unmatched"),
                    F.max(F.abs(F.col("gos") - F.col("gos_deg"))).alias("max_abs_dgos_deg"),
                    F.sum((F.col("n_px") != F.col("n_px_store")).cast("int")).alias("n_px_mismatch"))
                .toPandas())
    gj.to_csv(out / "c_grains_vs_store.csv", index=False)

    ref = vt[["scan_id", "feat_mean_kam_deg", "feat_gos_area_deg", "feat_gos_count_deg",
              "feat_n_grains"]]
    tab = ref.merge(pix, on="scan_id", how="left").merge(gos, on="scan_id", how="left")
    tab["d_kam"] = tab.mean_kam_spark - tab.feat_mean_kam_deg
    tab["d_grod_vs_gos_area"] = tab.mean_grod_spark - tab.feat_gos_area_deg     # identity
    tab["d_gos_area"] = tab.gos_area_spark - tab.feat_gos_area_deg
    tab["d_gos_count"] = tab.gos_count_spark - tab.feat_gos_count_deg
    tab["d_n_grains"] = tab.n_grains_spark - tab.feat_n_grains
    tab.to_csv(out / "c_features_vs_single_node.csv", index=False)

    dcols = ["d_kam", "d_grod_vs_gos_area", "d_gos_area", "d_gos_count"]
    # skipna=False: a NaN difference (e.g. a NaN that slipped into the store and
    # poisoned a Spark average) must FAIL the check, not be silently skipped --
    # pandas .max() skips NaN by default, which hid exactly that in testing.
    worst = {c: float(tab[c].abs().max(skipna=False)) for c in dcols}
    ok = (all(v < TOL_DEG for v in worst.values()) and bool((tab.d_n_grains == 0).all())
          and gj.unmatched.sum() == 0 and gj.n_px_mismatch.sum() == 0
          and gj.max_abs_dgos_deg.max(skipna=False) < TOL_DEG)
    for c in dcols:
        print(f"  max |{c:<20}| {worst[c]:.2e} deg   (tolerance {TOL_DEG:g})")
    print(f"  grain count differences   {int(tab.d_n_grains.abs().sum())}")
    print(f"  per-grain GOS vs grains table: {int(gj.grains.sum()):,} grains, "
          f"{int(gj.unmatched.sum())} unmatched, {int(gj.n_px_mismatch.sum())} pixel-count "
          f"mismatches, max |dGOS| {gj.max_abs_dgos_deg.max():.2e} deg")
    for mm, what in ((m1, "pixel means (no shuffle)"), (m2, "GOS from pixels (shuffle)"),
                     (m3, "grain-by-grain join (shuffle)")):
        print(f"  {what:<31} wall {mm.wall:6.1f} s   rows read {mm.stats['scan_rows']}   "
              f"shuffled {mm.stats['shuffle_write_records']} rows / {mb(mm.stats['shuffle_write_bytes'])} MiB   "
              f"{mm.stats['stages']} stages, {mm.stats['num_tasks']} tasks")
    log("c", m1.wall + m2.wall + m3.wall, ok,
        "max |d| " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))


# ---------------------------------------------------------------------------
# PART D  approximate quantiles
# ---------------------------------------------------------------------------
def part_d(spark, pts, vt, store, out, log, eps_list, column, repeats):
    import pyarrow.dataset as pds
    from pyspark.sql import functions as F
    probs = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    sel = pts.where(F.col("is_austenite") & F.col(column).isNotNull()).select(column)

    # exact reference, computed by a different engine (pyarrow + numpy, one node)
    t = time.perf_counter()
    ds = pds.dataset(store / "points", format="parquet", partitioning="hive")
    flt = (pds.field("is_austenite") == True) & pds.field(column).is_valid()   # noqa: E712
    flt = flt & pds.field("scan_id").isin(sorted(vt.scan_id))
    x = np.sort(ds.to_table(columns=[column], filter=flt).column(column).to_numpy(zero_copy_only=False))
    t_exact = time.perf_counter() - t
    n = len(x)
    exact = np.quantile(x, probs, method="inverted_cdf")

    # Timing design. The JVM keeps speeding up over the first several jobs
    # (code generation, JIT, file cache), so whichever relativeError runs first
    # looks slowest -- checkpoint 1 showed 4.7 s at 0.1 vs 1.7 s at 0.0001, and
    # reversing the order reversed the trend. So: two discarded warm-ups, then
    # ROUND-ROBIN over the settings (every setting gets an early and a late
    # slot) and the median per setting.
    for _ in range(2):
        sel.approxQuantile(column, probs, min(eps_list))
    walls = {eps: [] for eps in eps_list}
    result = {}
    for _ in range(repeats):
        for eps in eps_list:
            m = Measured(spark, f"d-{eps}")
            result[eps] = m.run(lambda: sel.approxQuantile(column, probs, eps))
            walls[eps].append(m.wall)
    rows, ok = [], True
    for eps in eps_list:
        q, wall = result[eps], statistics.median(walls[eps])
        for p, v, e in zip(probs, q, exact):
            lo = np.searchsorted(x, np.float32(v), "left") / n     # rank interval of v
            hi = np.searchsorted(x, np.float32(v), "right") / n
            rank_err = 0.0 if lo <= p <= hi else min(abs(p - lo), abs(p - hi))
            rows.append({"relative_error": eps, "p": p, "exact": float(e), "approx": float(v),
                         "abs_value_error_deg": abs(float(v) - float(e)),
                         "rank_error": rank_err, "within_guarantee": rank_err <= eps + 1.0 / n,
                         "wall_s": round(wall, 2), "n_values": n})
        ok &= all(r["within_guarantee"] for r in rows if r["relative_error"] == eps)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "d_quantiles.csv", index=False)

    print(f"  {column}: {n:,} austenite values; exact quantiles by pyarrow+numpy in {t_exact:.1f} s")
    print(f"  (Spark times: median of {repeats} round-robin runs after two discarded warm-ups)")
    print(f"  {'relErr':>8} {'wall s':>7} {'max rank err':>13} {'max |value err| deg':>20}  guarantee")
    for eps, g in tab.groupby("relative_error", sort=False):
        print(f"  {eps:>8g} {g.wall_s.iloc[0]:>7.2f} {g.rank_error.max():>13.2e} "
              f"{g.abs_value_error_deg.max():>20.2e}  {'held' if g.within_guarantee.all() else 'VIOLATED'}")
    log("d", float(tab.groupby("relative_error").wall_s.first().sum()), ok,
        f"{column}, {n} values, eps {eps_list}")


# ---------------------------------------------------------------------------
# PART E  unresolved fraction (D17)
# ---------------------------------------------------------------------------
def part_e(spark, pts, vt, out, log, inventory):
    from pyspark.sql import functions as F
    m = Measured(spark, "e-unresolved")
    t = m.run(lambda: pts.groupBy("scan_id", "tile_id").agg(
        F.count(F.lit(1)).alias("n"),
        F.sum((~F.col("is_austenite")).cast("long")).alias("n_unresolved"),
        F.sum((F.col("phase") == 0).cast("long")).alias("n_unindexed"),
        F.sum(((F.col("phase") != 0) & ~F.col("is_austenite")).cast("long")).alias("n_other_phase"),
    ).toPandas().sort_values(["scan_id", "tile_id"]))
    for c in ("unresolved", "unindexed", "other_phase"):
        t[f"pct_{c}"] = 100 * t[f"n_{c}"] / t.n
    t.to_csv(out / "e_unresolved_by_tile.csv", index=False)

    g = t.groupby("scan_id")
    mp = g[["n", "n_unresolved", "n_unindexed", "n_other_phase"]].sum()
    for c in ("unresolved", "unindexed", "other_phase"):
        mp[f"pct_{c}"] = 100 * mp[f"n_{c}"] / mp.n
    mp["tile_min_pct_unresolved"] = g.pct_unresolved.min()
    mp["tile_max_pct_unresolved"] = g.pct_unresolved.max()
    mp["tile_cv_unresolved"] = g.pct_unresolved.std() / g.pct_unresolved.mean()
    mp = mp.reset_index().merge(vt[["scan_id", "pct_austenite_raw", "pct_unindexed_raw"]],
                                on="scan_id", how="left")
    mp["d_pct_austenite"] = (100 - mp.pct_unresolved) - mp.pct_austenite_raw
    mp["d_pct_unindexed"] = mp.pct_unindexed - mp.pct_unindexed_raw
    mp.to_csv(out / "e_unresolved_by_map.csv", index=False)

    # which phase is the "other phase"? Phase ids differ between acquisition
    # campaigns (trap), so ids are named from each file's own header list.
    ph = (pts.groupBy("scan_id", "phase").agg(F.count(F.lit(1)).alias("n"),
                                              F.max(F.col("is_austenite").cast("int")).alias("is_aus"))
          .toPandas())
    ph["pct"] = 100 * ph.n / ph.groupby("scan_id").n.transform("sum")
    ph["phase_name"] = ""
    if inventory is not None and Path(inventory).exists():
        inv = pd.read_csv(inventory)
        names = {}
        for _, r in inv.dropna(subset=["phase_names"]).iterrows():
            for item in str(r["phase_names"]).split(";"):
                pid, _, nm = item.partition(":")
                if pid.strip().lstrip("-").isdigit():
                    names[(str(r["scan_id"]), int(pid))] = nm.strip()
        ph["phase_name"] = [("(unindexed)" if p == 0 else names.get((s_, int(p)), "?"))
                            for s_, p in zip(ph.scan_id, ph.phase)]
    else:
        print("  (no inventory.csv found: phase ids left unnamed)")
    ph.sort_values(["scan_id", "phase"]).to_csv(out / "e_phase_counts.csv", index=False)
    other = ph[(ph.phase != 0) & (ph.is_aus == 0)]
    if len(other):
        summ = (other.groupby(["phase", "phase_name"])
                .agg(maps=("scan_id", "nunique"), median_pct=("pct", "median"),
                     max_pct=("pct", "max")).reset_index())
        print("  non-austenite indexed phases (per-map % of all points):")
        print("  " + summ.to_string(index=False, float_format=lambda v: f"{v:.2f}").replace("\n", "\n  "))

    ok = bool((mp.d_pct_austenite.abs() < TOL_PCT).all() and (mp.d_pct_unindexed.abs() < TOL_PCT).all())
    # (comparisons with NaN are False, so a missing map fails here as it should)
    pd.set_option("display.width", 200)
    show = mp.sort_values("pct_unresolved", ascending=False)[
        ["scan_id", "pct_unresolved", "pct_unindexed", "pct_other_phase",
         "tile_min_pct_unresolved", "tile_max_pct_unresolved"]]
    print(show.head(10).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"  ... {len(mp)} maps. vs validation_table: max |d austenite %| "
          f"{mp.d_pct_austenite.abs().max():.1e}, max |d unindexed %| {mp.d_pct_unindexed.abs().max():.1e}")
    print(f"  wall {m.wall:.1f} s, {m.stats['files_read']} files, {m.stats['num_tasks']} tasks")
    log("e", m.wall, ok, f"{len(mp)} maps")



# ---------------------------------------------------------------------------
# PART F  are unresolved points missing at random?  (within-map tests)
# ---------------------------------------------------------------------------
# Across maps, the unresolved fraction rises with mean KAM and GOS (Spearman
# 0.86 / 0.81). That could be a condition-level coincidence. Part F asks the
# question INSIDE each map, where processing condition and step size are fixed:
#
#   F1  tiles   : do the tiles with more unresolved points also have higher
#                 KAM / GROD in the points that DID index?  (12 tiles per map;
#                 the evidence is the sign across 41 maps, not any one map)
#   F2  rings   : pixel level. For every pixel in a grain, find its nearest
#                 "edge" and classify it: another grain (ordinary boundary),
#                 an unindexed point, a point indexed as another phase, or the
#                 map border. Compare GROD at the SAME distance from the edge
#                 between edge types. Distance is counted in 8-connected rings
#                 (ring 1 = touching the edge). Comparing at equal distance is
#                 what removes the plain boundary effect: GROD is higher near
#                 ANY boundary, so "near unresolved" must be compared with
#                 "equally near an ordinary grain boundary", not with the grain
#                 interior.
#
#   F2 needs every pixel of a map in one place (a neighbourhood operation), so
#   unlike Part C nothing can be pre-aggregated: groupBy(scan_id).applyInPandas
#   ships whole maps to Python workers. The same function is also run as a
#   plain single-node loop; both must give identical numbers.
#
#   Unit of evidence: the MAP. Pixels are spatially correlated, so pixel-level
#   p-values would be meaningless. Tests are sign tests over maps.

RING_EDGES = [2, 3, 4, 6, 11]
RING_LABELS = ["1", "2", "3", "4-5", "6-10", ">10"]
EDGE_TYPES = ["grain_boundary", "unindexed", "other_phase", "map_edge", "tie"]
MIN_PX = 200            # minimum pixels in a (map, ring, edge type) cell to use it
INTERIOR = ["4-5", "6-10", ">10"]   # rings counted as grain interior for F1-interior
F2_COLS = ["scan_id", "tile_id", "ix", "iy", "phase", "is_austenite", "grain_id", "kam_deg", "grod_deg"]
F2_SCHEMA = ("scan_id string, tile_id int, ring string, edge string, n_px long, n_grod long, "
             "sum_grod double, sumsq_grod double, n_kam long, sum_kam double, sumsq_kam double")


def rings_for_map(pdf):
    """One map in, one small table out: per (tile, ring, edge type) the pixel
    count and the sums needed for mean and SD of GROD and KAM. Grain pixels only."""
    import numpy as np
    import pandas as pd
    from scipy import ndimage as ndi

    sid = str(pdf["scan_id"].iloc[0])
    nx, ny = int(pdf["ix"].max()) + 1, int(pdf["iy"].max()) + 1
    idx = pdf["iy"].to_numpy(np.int64) * nx + pdf["ix"].to_numpy(np.int64)

    def grid(col, fill, dtype):
        a = np.full(nx * ny, fill, dtype)
        a[idx] = pdf[col].to_numpy(dtype=dtype, na_value=fill) if dtype == float else pdf[col].to_numpy(dtype)
        return a.reshape(ny, nx)

    phase = grid("phase", -99, np.int16)
    aus = grid("is_austenite", False, bool)
    lab = grid("grain_id", -1, np.int64)
    grod = grid("grod_deg", np.nan, float)
    kam = grid("kam_deg", np.nan, float)
    tile = grid("tile_id", 0, np.int64)
    n_tiles = int(tile.max()) + 1

    unidx = phase == 0
    other = (~aus) & (phase != 0) & (phase != -99)
    L = np.where(aus, lab, -2)              # -2 = not austenite; -1 = austenite outside kept grains
    B = np.zeros((ny, nx), bool)            # austenite pixels touching (8-conn) a different grain
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ys = slice(max(0, -dy), ny - max(0, dy))
        xs = slice(max(0, -dx), nx - max(0, dx))
        yb = slice(ys.start + dy, ys.stop + dy)
        xb = slice(xs.start + dx, xs.stop + dx)
        a, b = L[ys, xs], L[yb, xb]
        diff = (a != b) & (a != -2) & (b != -2)
        B[ys, xs] |= diff
        B[yb, xb] |= diff

    def rings_to(mask):                     # chessboard rings to the nearest pixel of `mask`
        if not mask.any():
            return np.full(mask.shape, np.inf)
        return ndi.distance_transform_cdt(~mask, metric="chessboard").astype(float)

    iy_, ix_ = np.indices((ny, nx))
    R = np.stack([rings_to(B) + 1,          # a boundary pixel is ring 1 from the other grain
                  rings_to(unidx),
                  rings_to(other),
                  np.minimum.reduce([ix_, iy_, nx - 1 - ix_, ny - 1 - iy_]) + 1.0])
    rmin = R.min(axis=0)
    etype = np.where((R == rmin).sum(axis=0) > 1, 4, R.argmin(axis=0))

    sel = lab >= 0
    ring = np.digitize(rmin[sel], RING_EDGES)
    nr, ne = len(RING_LABELS), len(EDGE_TYPES)
    key = (tile[sel] * nr + ring) * ne + etype[sel]
    nk = n_tiles * nr * ne
    g, k = grod[sel], kam[sel]
    gv, kv = np.isfinite(g), np.isfinite(k)
    cnt = lambda w=None: np.bincount(key, weights=w, minlength=nk)
    out = pd.DataFrame({
        "n_px": cnt(), "n_grod": cnt(gv.astype(float)),
        "sum_grod": cnt(np.where(gv, g, 0.0)), "sumsq_grod": cnt(np.where(gv, g * g, 0.0)),
        "n_kam": cnt(kv.astype(float)),
        "sum_kam": cnt(np.where(kv, k, 0.0)), "sumsq_kam": cnt(np.where(kv, k * k, 0.0)),
    })
    i = np.arange(nk)
    out["tile_id"] = (i // (nr * ne)).astype("int32")
    out["ring"] = [RING_LABELS[j] for j in (i // ne) % nr]
    out["edge"] = [EDGE_TYPES[j] for j in i % ne]
    out["scan_id"] = sid
    out = out[out.n_px > 0]
    for c in ("n_px", "n_grod", "n_kam"):
        out[c] = out[c].round().astype("int64")
    return out[["scan_id", "tile_id", "ring", "edge", "n_px", "n_grod", "sum_grod", "sumsq_grod",
                "n_kam", "sum_kam", "sumsq_kam"]].reset_index(drop=True)


def _sign_test(x):
    """Two-sided sign test on ratios vs 1 (or differences vs 0 after the caller shifts)."""
    from scipy.stats import binomtest
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x != 0)]
    if len(x) == 0:
        return 0, 0, float("nan")
    k = int((x > 0).sum())
    return k, len(x), float(binomtest(k, len(x), 0.5).pvalue)


def part_f(spark, pts, vt, store, out, log, baseline):
    from pyspark.sql import functions as F
    from scipy.stats import spearmanr

    # ---- F1: tiles -------------------------------------------------------------
    m1 = Measured(spark, "f1-tiles")
    t = m1.run(lambda: pts.groupBy("scan_id", "tile_id").agg(
        F.count(F.lit(1)).alias("n"),
        F.sum((~F.col("is_austenite")).cast("long")).alias("n_unresolved"),
        F.avg(F.when(F.col("is_austenite"), F.col("kam_deg"))).alias("mean_kam"),
        F.avg("grod_deg").alias("mean_grod")).toPandas())
    t["pct_unresolved"] = 100 * t.n_unresolved / t.n
    t = t.sort_values(["scan_id", "tile_id"]).reset_index(drop=True)
    per = []
    for sid, g in t.groupby("scan_id"):
        per.append({"scan_id": sid,
                    "rho_unres_kam": spearmanr(g.pct_unresolved, g.mean_kam)[0],
                    "rho_unres_grod": spearmanr(g.pct_unresolved, g.mean_grod)[0],
                    "tile_range_pct_unresolved": g.pct_unresolved.max() - g.pct_unresolved.min()})
    per = pd.DataFrame(per)
    dm = t[["scan_id", "pct_unresolved", "mean_kam", "mean_grod"]].copy()
    for c in ("pct_unresolved", "mean_kam", "mean_grod"):
        dm[c] = dm[c] - dm.groupby("scan_id")[c].transform("mean")
    print(f"  F1  {len(t)} tiles in {len(per)} maps   wall {m1.wall:.1f} s   (all pixels; confounded by "
          "edge density -- see F1-interior)")
    for c, lab in (("kam", "mean KAM"), ("grod", "mean GROD")):
        k, n, p = _sign_test(per[f"rho_unres_{c}"])
        r_pooled = np.corrcoef(dm.pct_unresolved, dm[f"mean_{c}"])[0, 1]
        print(f"      unresolved % vs {lab:<9}: per-map Spearman > 0 in {k}/{n} maps (sign test p = {p:.2g}), "
              f"median rho {per[f'rho_unres_{c}'].median():+.2f}; pooled within-map r {r_pooled:+.2f}")

    # ---- F2: rings, distributed ---------------------------------------------------
    m2 = Measured(spark, "f2-rings-spark")
    sp = m2.run(lambda: pts.select(*F2_COLS).groupBy("scan_id")
                .applyInPandas(rings_for_map, schema=F2_SCHEMA).toPandas())
    KEYS = ["scan_id", "tile_id", "ring", "edge"]
    sp = sp.sort_values(KEYS).reset_index(drop=True)
    sp.to_csv(out / "f2_rings_by_tile.csv", index=False)
    n_grain_px = pts.where(F.col("grain_id") >= 0).count()
    conserved = int(sp.n_px.sum()) == int(n_grain_px)
    print(f"  F2  applyInPandas over {sp.scan_id.nunique()} maps: wall {m2.wall:.1f} s, "
          f"shuffled {m2.stats['shuffle_write_records']} rows / {mb(m2.stats['shuffle_write_bytes'])} MiB "
          f"(whole maps must move: no pre-aggregation possible)")
    print(f"      pixels accounted for: {int(sp.n_px.sum()):,} of {int(n_grain_px):,} grain pixels "
          f"-> {'conserved' if conserved else 'MISMATCH'}")

    same = None
    if baseline:
        import pyarrow.dataset as pds
        ds = pds.dataset(store / "points", format="parquet", partitioning="hive")
        t0 = time.perf_counter()
        parts = []
        for sid in sorted(vt.scan_id):
            pdf = ds.to_table(columns=F2_COLS, filter=pds.field("scan_id") == sid).to_pandas()
            parts.append(rings_for_map(pdf))
        t_single = time.perf_counter() - t0
        sn = pd.concat(parts).sort_values(KEYS).reset_index(drop=True)
        num = ["n_px", "n_grod", "sum_grod", "sumsq_grod", "n_kam", "sum_kam", "sumsq_kam"]
        same = (len(sn) == len(sp) and (sn[KEYS].astype(str).values == sp[KEYS].astype(str).values).all()
                and np.allclose(sn[num].to_numpy(float), sp[num].to_numpy(float), rtol=1e-9, atol=1e-6))
        print(f"      single-node loop, same function: {t_single:.1f} s  -> Spark/single-node "
              f"{t_single / m2.wall:.2f}x speed-up; results {'identical' if same else 'DIFFER'}")

    # ---- F1-interior: the tile test again, using only pixels >= 4 rings from
    #      ANY edge. More unresolved patches means more edge, and GROD is higher
    #      near every edge, so the plain tile test is confounded by edge density
    #      (the synthetic null in testing gave pooled r ~ +0.4 with no planted
    #      effect). Restricting to the interior removes most of that geometry.
    num = ["n_px", "n_grod", "sum_grod", "sumsq_grod", "n_kam", "sum_kam", "sumsq_kam"]
    it = (sp[sp.ring.isin(INTERIOR)].groupby(["scan_id", "tile_id"])[num].sum().reset_index())
    it["int_grod"] = it.sum_grod / it.n_grod.where(it.n_grod >= MIN_PX)
    it["int_kam"] = it.sum_kam / it.n_kam.where(it.n_kam >= MIN_PX)
    ti = t.merge(it[["scan_id", "tile_id", "n_grod", "int_grod", "int_kam"]], on=["scan_id", "tile_id"],
                 how="left").rename(columns={"n_grod": "n_interior_px"})
    ti.to_csv(out / "f1_tiles.csv", index=False)
    per_i = []
    for sid, g in ti.groupby("scan_id"):
        g = g.dropna(subset=["int_grod", "int_kam"])
        per_i.append({"scan_id": sid, "n_tiles": len(g),
                      "rho_unres_int_kam": spearmanr(g.pct_unresolved, g.int_kam)[0] if len(g) >= 6 else np.nan,
                      "rho_unres_int_grod": spearmanr(g.pct_unresolved, g.int_grod)[0] if len(g) >= 6 else np.nan})
    per = per.merge(pd.DataFrame(per_i), on="scan_id", how="left")
    per.to_csv(out / "f1_within_map.csv", index=False)
    dmi = ti.dropna(subset=["int_grod", "int_kam"])[["scan_id", "pct_unresolved", "int_kam", "int_grod"]].copy()
    for c in ("pct_unresolved", "int_kam", "int_grod"):
        dmi[c] = dmi[c] - dmi.groupby("scan_id")[c].transform("mean")
    print(f"  F1-interior (pixels >= 4 rings from any edge; median {int(ti.n_interior_px.median())} px per tile):")
    for c, lab in (("kam", "interior KAM"), ("grod", "interior GROD")):
        k, n, p = _sign_test(per[f"rho_unres_int_{c}"])
        r_pooled = np.corrcoef(dmi.pct_unresolved, dmi[f"int_{c}"])[0, 1] if len(dmi) > 2 else np.nan
        print(f"      unresolved % vs {lab:<13}: per-map Spearman > 0 in {k}/{n} maps (sign test p = {p:.2g}), "
              f"median rho {per[f'rho_unres_int_{c}'].median():+.2f}; pooled within-map r {r_pooled:+.2f}")

    # ---- F2 summary: per map, ratio of GROD at an unresolved edge to GROD at an
    #      ordinary grain boundary, at the same ring
    sp = sp.groupby(["scan_id", "ring", "edge"])[num].sum().reset_index()
    sp.to_csv(out / "f2_rings.csv", index=False)
    sp["mean_grod"] = sp.sum_grod / sp.n_grod.where(sp.n_grod > 0)
    sp["mean_kam"] = sp.sum_kam / sp.n_kam.where(sp.n_kam > 0)
    rows = []
    for sid, g in sp.groupby("scan_id"):
        gi = g.set_index(["ring", "edge"])
        for ring in RING_LABELS[:4]:
            if (ring, "grain_boundary") not in gi.index:
                continue
            ref = gi.loc[(ring, "grain_boundary")]
            for e in ("unindexed", "other_phase"):
                if (ring, e) not in gi.index:
                    continue
                c = gi.loc[(ring, e)]
                ok_g = c.n_grod >= MIN_PX and ref.n_grod >= MIN_PX
                ok_k = c.n_kam >= MIN_PX and ref.n_kam >= MIN_PX
                rows.append({"scan_id": sid, "ring": ring, "edge": e,
                             "n_px_edge": int(c.n_px), "n_px_gb": int(ref.n_px),
                             "grod_ratio": c.mean_grod / ref.mean_grod if ok_g else np.nan,
                             "kam_ratio": c.mean_kam / ref.mean_kam if ok_k else np.nan})
    ratios = pd.DataFrame(rows)
    ratios.to_csv(out / "f2_ratios_by_map.csv", index=False)

    summ = []
    for (ring, e), g in ratios.groupby(["ring", "edge"], sort=False):
        for q in ("grod", "kam"):
            r = g[f"{q}_ratio"]
            k, n, p = _sign_test(r - 1.0)
            summ.append({"ring": ring, "edge": e, "quantity": q.upper(), "maps_ratio_gt_1": k,
                         "maps_evaluated": n, "median_ratio": float(r.median()) if n else np.nan,
                         "sign_test_p": p})
    summ = pd.DataFrame(summ)
    summ["ring"] = pd.Categorical(summ.ring, RING_LABELS, ordered=True)
    summ = summ.sort_values(["quantity", "edge", "ring"]).reset_index(drop=True)
    summ.to_csv(out / "f2_summary.csv", index=False)
    print("      pixels next to an unresolved point vs pixels equally close to an ordinary grain "
          "boundary\n      (ratio > 1: more deformation next to the unresolved point):")
    print("      " + summ.to_string(index=False, float_format=lambda v: f"{v:.3g}").replace("\n", "\n      "))
    share = sp.groupby("edge").n_px.sum() / sp.n_px.sum()
    print("      share of grain pixels by nearest edge: "
          + ", ".join(f"{e} {100 * share.get(e, 0):.1f}%" for e in EDGE_TYPES))

    ok = bool(conserved and (same is None or same))
    log("f", m1.wall + m2.wall, ok,
        f"consistency: pixels {'conserved' if conserved else 'MISMATCH'}"
        + ("" if same is None else f", spark==single-node {same}"))


# ---------------------------------------------------------------------------
# PART F3  within-grain test: is the missing-points effect local or grain-level?
# ---------------------------------------------------------------------------
# Part F2 found that pixels touching an unindexed point have higher GROD than
# pixels equally close to an ordinary grain boundary (ring 1, 30/32 uncleaned
# maps). Two explanations remain, and they mean different things:
#
#   LOCAL       points fail to index exactly where the lattice is most distorted,
#               so their surviving neighbours are distorted too;
#   GRAIN-LEVEL unindexed patches sit preferentially in grains that are more
#               deformed overall (or larger: GROD grows with grain size).
#
# F3a  (local)  Inside ONE grain, compare pixels touching an unindexed point with
#      pixels of the SAME grain at the SAME distance from the nearest other grain,
#      but far (>= 3 rings) from any unresolved point. Same grain removes grain
#      size and grain GOS; same distance removes the "GROD is higher near a grain
#      boundary" effect.
#        Trap avoided: an unindexed patch can sit ON a grain boundary and hide it.
#        Distance to the other grain is therefore measured THROUGH unresolved
#        points (only pixels of another grain count as "other grain"), so a pixel
#        beside a boundary-hugging patch is correctly seen as near the boundary.
# F3b  (grain-level) Compare GOS of grains that touch unindexed points with GOS of
#      grains that touch no unresolved point, within size classes of the same map.
#
#  Other-phase points are run through both tests as the control (F2 showed no
#  effect for them). Grains touching the map border are excluded (their distance
#  to the next grain is unknown). The map is the unit of evidence: sign tests over
#  maps, effects reported in degrees (ratios are unstable where GROD is small).

F3_STRATA = [2, 3, 4, 6, 11]        # distance-to-other-grain rings: 1, 2, 3, 4-5, 6-10, (>10 dropped)
F3_MARGIN = 11                       # box margin around each grain: exact distances up to 10 rings
F3_MIN_CELL = 3                      # pixels per group in a (grain, stratum) cell
F3_COLS = ["scan_id", "ix", "iy", "phase", "is_austenite", "grain_id", "kam_deg", "grod_deg"]
F3_SCHEMA = ("scan_id string, grain_id int, n_px long, gos double, border boolean, "
             "n_un_contact long, n_ot_contact long, "
             "d_grod_un double, d_kam_un double, w_un double, "
             "d_grod_ot double, d_kam_ot double, w_ot double")


def grain_contrasts_for_map(pdf):
    """One map in, one row per grain out."""
    import numpy as np
    import pandas as pd
    from scipy import ndimage as ndi

    sid = str(pdf["scan_id"].iloc[0])
    nx, ny = int(pdf["ix"].max()) + 1, int(pdf["iy"].max()) + 1
    idx = pdf["iy"].to_numpy(np.int64) * nx + pdf["ix"].to_numpy(np.int64)

    def grid(col, fill, dtype):
        a = np.full(nx * ny, fill, dtype)
        a[idx] = pdf[col].to_numpy(dtype=dtype, na_value=fill) if dtype == float else pdf[col].to_numpy(dtype)
        return a.reshape(ny, nx)

    phase = grid("phase", -99, np.int16)
    aus = grid("is_austenite", False, bool)
    lab = grid("grain_id", -1, np.int64)
    grod = grid("grod_deg", np.nan, float)
    kam = grid("kam_deg", np.nan, float)
    unidx = phase == 0
    other = (~aus) & (phase != 0) & (phase != -99)
    L = np.where(aus, lab, -2)          # -2 = not austenite (never "another grain")

    def rings_to(mask):
        if not mask.any():
            return np.full(mask.shape, np.inf)
        return ndi.distance_transform_cdt(~mask, metric="chessboard").astype(float)

    r_un, r_ot = rings_to(unidx), rings_to(other)
    nk = len(F3_STRATA)                 # strata 0..nk-1 used; index nk = ">10", dropped

    def contrast(k, A, B, g, km):
        """Weighted mean over strata of mean(A) - mean(B); weight = min(nA, nB)."""
        out = []
        for v in (g, km):
            fin = np.isfinite(v)
            a_n = np.bincount(k[A & fin], minlength=nk + 1)[:nk]
            b_n = np.bincount(k[B & fin], minlength=nk + 1)[:nk]
            a_s = np.bincount(k[A & fin], weights=v[A & fin], minlength=nk + 1)[:nk]
            b_s = np.bincount(k[B & fin], weights=v[B & fin], minlength=nk + 1)[:nk]
            ok = (a_n >= F3_MIN_CELL) & (b_n >= F3_MIN_CELL)
            if not ok.any():
                out.append((np.nan, 0.0))
                continue
            w = np.minimum(a_n, b_n)[ok].astype(float)
            d = a_s[ok] / a_n[ok] - b_s[ok] / b_n[ok]
            out.append((float((w * d).sum() / w.sum()), float(w.sum())))
        (dg, wg), (dk, _) = out
        return dg, dk, wg

    rows = []
    for g, sl in enumerate(ndi.find_objects(lab + 1)):
        if sl is None:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        border = y0 == 0 or x0 == 0 or y1 == ny or x1 == nx
        Y0, Y1 = max(y0 - F3_MARGIN, 0), min(y1 + F3_MARGIN, ny)
        X0, X1 = max(x0 - F3_MARGIN, 0), min(x1 + F3_MARGIN, nx)
        sub = L[Y0:Y1, X0:X1]
        own = sub == g
        oth = (sub != g) & (sub != -2)              # pixels of ANOTHER grain only
        dk = (ndi.distance_transform_cdt(~oth, metric="chessboard")[own].astype(float)
              if oth.any() else np.full(int(own.sum()), np.inf))
        k = np.digitize(dk, F3_STRATA)             # 0 = ring 1 ... nk = >10 (dropped)
        ru, ro = r_un[Y0:Y1, X0:X1][own], r_ot[Y0:Y1, X0:X1][own]
        gv, kv = grod[Y0:Y1, X0:X1][own], kam[Y0:Y1, X0:X1][own]
        far = (ru >= 3) & (ro >= 3)
        A_un = (ru == 1) & (ro >= 3)
        A_ot = (ro == 1) & (ru >= 3)
        dgu, dku, wu = contrast(k, A_un, far, gv, kv)
        dgo, dko, wo = contrast(k, A_ot, far, gv, kv)
        rows.append((sid, g, int(own.sum()), float(np.nanmean(gv)) if np.isfinite(gv).any() else np.nan,
                     bool(border), int((ru == 1).sum()), int((ro == 1).sum()),
                     dgu, dku, wu, dgo, dko, wo))
    return pd.DataFrame(rows, columns=["scan_id", "grain_id", "n_px", "gos", "border", "n_un_contact",
                                       "n_ot_contact", "d_grod_un", "d_kam_un", "w_un",
                                       "d_grod_ot", "d_kam_ot", "w_ot"])


def _f3b_map(m):
    """Size-matched GOS difference: grains touching unindexed (>= 3 contact
    pixels) vs grains touching no unresolved point, within size quintiles."""
    res = {}
    none = (m.n_un_contact == 0) & (m.n_ot_contact == 0)
    for key, contact in (("un", m.n_un_contact >= 3), ("ot", (m.n_ot_contact >= 3) & (m.n_un_contact == 0))):
        sub = m[contact | none].copy()
        if contact.sum() < 10 or none.sum() < 10:
            res[key] = (np.nan, int(contact.sum()))
            continue
        sub["is_c"] = contact[contact | none]
        sub["bin"] = pd.qcut(np.log(sub.n_px), 5, labels=False, duplicates="drop")
        num = den = 0.0
        for _, b in sub.groupby("bin"):
            c, n = b[b.is_c], b[~b.is_c]
            if len(c) >= 5 and len(n) >= 5:
                w = min(len(c), len(n))
                num += w * (c.gos.median() - n.gos.median())
                den += w
        res[key] = (num / den if den else np.nan, int(contact.sum()))
    return res


def part_f3(spark, pts, grs, vt, out, log):
    from pyspark.sql import functions as F
    m = Measured(spark, "f3-grains")
    gdf = m.run(lambda: pts.select(*F3_COLS).groupBy("scan_id")
                .applyInPandas(grain_contrasts_for_map, schema=F3_SCHEMA).toPandas())
    gdf = gdf.sort_values(["scan_id", "grain_id"]).reset_index(drop=True)
    gdf.to_csv(out / "f3_grains.csv", index=False)

    # consistency: every grain present, GOS identical to the grains table
    ref = grs.select("scan_id", "grain_id", "gos_deg", F.col("n_px").alias("n_px_store")).toPandas()
    j = gdf.merge(ref, on=["scan_id", "grain_id"], how="outer")
    dgos = float((j.gos - j.gos_deg).abs().max(skipna=False))
    npx_ok = bool((j.n_px == j.n_px_store).all())
    print(f"  F3 applyInPandas: {len(gdf):,} grains in {gdf.scan_id.nunique()} maps, wall {m.wall:.1f} s; "
          f"vs grains table: max |dGOS| {dgos:.1e} deg, pixel counts {'match' if npx_ok else 'MISMATCH'}")

    cleaned = {}
    if "raw_equals_processed" in vt.columns:
        cleaned = dict(zip(vt.scan_id, ~vt.raw_equals_processed.astype(bool)))
    inner = gdf[~gdf.border]
    rows = []
    for sid, g in inner.groupby("scan_id"):
        r = {"scan_id": sid, "cleaned": cleaned.get(sid, np.nan), "interior_grains": len(g)}
        for key in ("un", "ot"):
            q = g[g[f"w_{key}"] > 0]
            r[f"a_grains_{key}"] = len(q)
            r[f"a_med_dgrod_{key}"] = q[f"d_grod_{key}"].median() if len(q) >= 10 else np.nan
            r[f"a_med_dkam_{key}"] = q[f"d_kam_{key}"].median() if len(q) >= 10 else np.nan
            r[f"a_frac_pos_{key}"] = (q[f"d_grod_{key}"] > 0).mean() if len(q) >= 10 else np.nan
        b = _f3b_map(g)
        for key in ("un", "ot"):
            r[f"b_dgos_{key}"], r[f"b_contact_grains_{key}"] = b[key]
        r["map_gos"] = np.average(g.gos.fillna(0), weights=g.n_px)
        rows.append(r)
    bym = pd.DataFrame(rows)
    bym.to_csv(out / "f3_by_map.csv", index=False)

    def line(label, col, subset):
        x = bym.loc[subset, col].dropna()
        k, n, p = _sign_test(x)
        med = x.median() if len(x) else np.nan
        print(f"      {label:<46} {k:>2}/{n:<2} maps > 0   median {med:+.3f} deg   sign test p = {p:.2g}")
        return {"test": label, "column": col, "maps_pos": k, "maps": n, "median_deg": med, "p": p}

    allm = bym.scan_id.notna()
    unc = bym.cleaned == False   # noqa: E712
    cln = bym.cleaned == True    # noqa: E712
    summ = []
    print("  F3a LOCAL: same grain, same distance from the next grain; touching vs far from the point")
    print(f"      (grains with a usable comparison: unindexed {int(bym.a_grains_un.sum()):,}, "
          f"other phase {int(bym.a_grains_ot.sum()):,})")
    summ.append(line("GROD, unindexed, all maps", "a_med_dgrod_un", allm))
    summ.append(line("GROD, unindexed, uncleaned maps", "a_med_dgrod_un", unc))
    summ.append(line("GROD, unindexed, cleaned maps", "a_med_dgrod_un", cln))
    summ.append(line("KAM,  unindexed, all maps", "a_med_dkam_un", allm))
    summ.append(line("GROD, other phase (control), all maps", "a_med_dgrod_ot", allm))
    summ.append(line("KAM,  other phase (control), all maps", "a_med_dkam_ot", allm))
    print("  F3b GRAIN-LEVEL: GOS of grains touching the points vs grains touching none, same size class")
    summ.append(line("GOS, unindexed-contact grains, all maps", "b_dgos_un", allm))
    summ.append(line("GOS, unindexed-contact grains, uncleaned", "b_dgos_un", unc))
    summ.append(line("GOS, unindexed-contact grains, cleaned", "b_dgos_un", cln))
    summ.append(line("GOS, other-phase-contact grains (control)", "b_dgos_ot", allm))
    pd.DataFrame(summ).to_csv(out / "f3_summary.csv", index=False)

    ok = dgos < TOL_DEG and npx_ok
    log("f3", m.wall, ok, f"consistency: GOS vs grains table {dgos:.1e} deg, pixel counts {npx_ok}")



# ---------------------------------------------------------------------------
# PART F4  noise or distortion?  F3a repeated with pattern-quality matching
# ---------------------------------------------------------------------------
# F3a found that pixels touching an unindexed point carry +0.97 deg more GROD than
# pixels of the same grain at the same distance from the next grain. Two
# readings remained: (1) real lattice distortion next to the failed points, or
# (2) orientation NOISE -- pixels next to a failed point have poorer diffraction
# patterns, and poorer patterns give noisier orientations, which inflate GROD/KAM.
#
# F4 removes the part of GROD that pattern quality predicts, then repeats F3a.
# Within each map, the typical GROD at each level of pattern quality (20 classes
# of within-map rank of mean angular deviation, MAD; repeated with band contrast,
# BC) is learned from pixels FAR from any unresolved point, subtracted from every
# pixel, and the touching-vs-far comparison is run on what remains. If the effect
# survives, pattern quality does not explain it. (Coarse quintile matching was
# tried first and failed a planted-noise test: it left 42% of a pure-noise effect,
# because touching pixels are still poorer than far ones inside a quintile.)
#   Caveat (stated in the output): distortion itself degrades patterns, so
#   matching on pattern quality also removes part of a REAL effect. The matched
#   value is therefore a conservative lower bound, not an exact split.

F4_NQ = 20                                    # pattern-quality classes for the adjustment curve
F4_COLS = F3_COLS + ["band_contrast", "mean_angular_deviation"]
F4_SCHEMA = ("scan_id string, grain_id int, border boolean, "
             "d_un double, d_un_mad double, d_un_bc double, w_un double, w_un_mad double, w_un_bc double, "
             "d_ot double, d_ot_mad double, d_ot_bc double, w_ot double, w_ot_mad double, w_ot_bc double, "
             "dq_un_mad double, dq_un_bc double")


def grain_contrasts_matched(pdf):
    """One map in, one row per grain out: GROD difference touching vs far with
    no adjustment (= F3a), after removing the GROD predicted by MAD, and by BC;
    plus how much poorer the touching pixels' patterns are (rank difference)."""
    import numpy as np
    import pandas as pd
    from scipy import ndimage as ndi

    sid = str(pdf["scan_id"].iloc[0])
    nx, ny = int(pdf["ix"].max()) + 1, int(pdf["iy"].max()) + 1
    idx = pdf["iy"].to_numpy(np.int64) * nx + pdf["ix"].to_numpy(np.int64)

    def grid(col, fill, dtype):
        a = np.full(nx * ny, fill, dtype)
        a[idx] = pdf[col].to_numpy(dtype=dtype, na_value=fill) if dtype == float else pdf[col].to_numpy(dtype)
        return a.reshape(ny, nx)

    phase = grid("phase", -99, np.int16)
    aus = grid("is_austenite", False, bool)
    lab = grid("grain_id", -1, np.int64)
    grod = grid("grod_deg", np.nan, float)
    mad = grid("mean_angular_deviation", np.nan, float)
    bc = grid("band_contrast", np.nan, float)
    unidx = phase == 0
    other = (~aus) & (phase != 0) & (phase != -99)
    L = np.where(aus, lab, -2)

    # within-map percentile ranks over grain pixels; high MAD = poor, low BC = poor
    gp = (lab >= 0) & np.isfinite(mad) & np.isfinite(bc)
    q_mad = np.full((ny, nx), -1, np.int64)
    q_bc = np.full((ny, nx), -1, np.int64)
    r_mad = np.full((ny, nx), np.nan)
    r_bc = np.full((ny, nx), np.nan)
    if gp.any():
        r_mad[gp] = pd.Series(mad[gp]).rank(pct=True).to_numpy()
        r_bc[gp] = pd.Series(-bc[gp]).rank(pct=True).to_numpy()     # sign flipped: high rank = poor
        q_mad[gp] = np.minimum((r_mad[gp] * F4_NQ).astype(int), F4_NQ - 1)
        q_bc[gp] = np.minimum((r_bc[gp] * F4_NQ).astype(int), F4_NQ - 1)

    def rings_to(mask):
        if not mask.any():
            return np.full(mask.shape, np.inf)
        return ndi.distance_transform_cdt(~mask, metric="chessboard").astype(float)

    r_un, r_ot = rings_to(unidx), rings_to(other)
    nk = len(F3_STRATA)

    def contrast(cell, ncell, A, B, v):
        fin = np.isfinite(v) & (cell >= 0) & (cell < ncell)
        a_n = np.bincount(cell[A & fin], minlength=ncell)
        b_n = np.bincount(cell[B & fin], minlength=ncell)
        a_s = np.bincount(cell[A & fin], weights=v[A & fin], minlength=ncell)
        b_s = np.bincount(cell[B & fin], weights=v[B & fin], minlength=ncell)
        ok = (a_n >= F3_MIN_CELL) & (b_n >= F3_MIN_CELL)
        if not ok.any():
            return np.nan, 0.0
        w = np.minimum(a_n, b_n)[ok].astype(float)
        d = a_s[ok] / a_n[ok] - b_s[ok] / b_n[ok]
        return float((w * d).sum() / w.sum()), float(w.sum())

    # adjustment curves: mean GROD per quality class, learned from far pixels only
    farmap = gp & (r_un >= 3) & (r_ot >= 3) & np.isfinite(grod)

    def residual(q):
        cnt = np.bincount(q[farmap], minlength=F4_NQ)
        sm = np.bincount(q[farmap], weights=grod[farmap], minlength=F4_NQ)
        curve = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)
        res = np.full((ny, nx), np.nan)
        res[gp] = grod[gp] - curve[q[gp]]
        return res

    res_mad, res_bc = residual(q_mad), residual(q_bc)

    rows = []
    for g, sl in enumerate(ndi.find_objects(lab + 1)):
        if sl is None:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        border = y0 == 0 or x0 == 0 or y1 == ny or x1 == nx
        Y0, Y1 = max(y0 - F3_MARGIN, 0), min(y1 + F3_MARGIN, ny)
        X0, X1 = max(x0 - F3_MARGIN, 0), min(x1 + F3_MARGIN, nx)
        sub = L[Y0:Y1, X0:X1]
        own = sub == g
        oth = (sub != g) & (sub != -2)
        dk = (ndi.distance_transform_cdt(~oth, metric="chessboard")[own].astype(float)
              if oth.any() else np.full(int(own.sum()), np.inf))
        k = np.digitize(dk, F3_STRATA)
        ru, ro = r_un[Y0:Y1, X0:X1][own], r_ot[Y0:Y1, X0:X1][own]
        gv = grod[Y0:Y1, X0:X1][own]
        gm, gb_ = res_mad[Y0:Y1, X0:X1][own], res_bc[Y0:Y1, X0:X1][own]
        rm, rb = r_mad[Y0:Y1, X0:X1][own], r_bc[Y0:Y1, X0:X1][own]
        far = (ru >= 3) & (ro >= 3)
        A_un = (ru == 1) & (ro >= 3)
        A_ot = (ro == 1) & (ru >= 3)
        k_ok = np.where(k < nk, k, -1)
        out = [sid, g, bool(border)]
        for A in (A_un, A_ot):
            d0, w0 = contrast(k_ok, nk, A, far, gv)
            dm, wm = contrast(k_ok, nk, A, far, gm)
            db, wb = contrast(k_ok, nk, A, far, gb_)
            out += [d0, dm, db]
            out_w = [w0, wm, wb]
            out += out_w
        dq_m, _ = contrast(k_ok, nk, A_un, far, rm)       # rank difference, touching - far
        dq_b, _ = contrast(k_ok, nk, A_un, far, rb)
        rows.append(out + [dq_m, dq_b])
    cols = ["scan_id", "grain_id", "border", "d_un", "d_un_mad", "d_un_bc", "w_un", "w_un_mad", "w_un_bc",
            "d_ot", "d_ot_mad", "d_ot_bc", "w_ot", "w_ot_mad", "w_ot_bc", "dq_un_mad", "dq_un_bc"]
    return pd.DataFrame(rows, columns=cols)


def part_f4(spark, pts, vt, out, log):
    m = Measured(spark, "f4-grains")
    gdf = m.run(lambda: pts.select(*F4_COLS).groupBy("scan_id")
                .applyInPandas(grain_contrasts_matched, schema=F4_SCHEMA).toPandas())
    gdf.to_csv(out / "f4_grains.csv", index=False)
    print(f"  F4 applyInPandas: {len(gdf):,} grains in {gdf.scan_id.nunique()} maps, wall {m.wall:.1f} s")
    cleaned = dict(zip(vt.scan_id, ~vt.raw_equals_processed.astype(bool))) if "raw_equals_processed" in vt else {}
    inner = gdf[~gdf.border]
    rows = []
    for sid, g in inner.groupby("scan_id"):
        r = {"scan_id": sid, "cleaned": cleaned.get(sid, np.nan)}
        for key in ("un", "ot"):
            for suf in ("", "_mad", "_bc"):
                q = g[g[f"w_{key}{suf}"] > 0][f"d_{key}{suf}"]
                r[f"med_d_{key}{suf}"] = q.median() if len(q) >= 10 else np.nan
                r[f"grains_{key}{suf}"] = len(q)
        for suf in ("mad", "bc"):
            q = g[f"dq_un_{suf}"].dropna()
            r[f"med_rank_gap_{suf}"] = q.median() if len(q) >= 10 else np.nan
        rows.append(r)
    bym = pd.DataFrame(rows)
    bym.to_csv(out / "f4_by_map.csv", index=False)

    summ = []

    def line(label, col):
        x = bym[col].dropna()
        k, n, p = _sign_test(x)
        print(f"      {label:<52} {k:>2}/{n:<2} maps > 0   median {x.median():+.3f}   sign test p = {p:.2g}")
        summ.append({"test": label, "column": col, "maps_pos": k, "maps": n, "median": x.median(), "p": p})

    print("  How much poorer are the patterns of pixels touching an unindexed point? (within-grain rank gap, 0-1)")
    line("MAD rank gap, touching - far (positive = poorer)", "med_rank_gap_mad")
    line("BC rank gap, touching - far (positive = poorer)", "med_rank_gap_bc")
    print("  GROD difference touching - far, same grain and distance (deg):")
    line("unindexed, no quality matching (= F3a)", "med_d_un")
    line("unindexed, adjusted for MAD", "med_d_un_mad")
    line("unindexed, adjusted for BC", "med_d_un_bc")
    line("other phase (control), no adjustment", "med_d_ot")
    line("other phase (control), adjusted for MAD", "med_d_ot_mad")
    line("other phase (control), adjusted for BC", "med_d_ot_bc")
    keep = (bym.med_d_un.abs() > 0.05)
    frac = (bym.loc[keep, "med_d_un_mad"] / bym.loc[keep, "med_d_un"]).dropna()
    print(f"  share of the unindexed effect that survives MAD adjustment: median {frac.median():.2f} "
          f"(IQR {frac.quantile(0.25):.2f}-{frac.quantile(0.75):.2f}) over {len(frac)} maps")
    print("  Caveat: distortion itself degrades patterns, so the adjustment also removes part of a real effect;"
          " the adjusted value is a conservative lower bound.")
    pd.DataFrame(summ).to_csv(out / "f4_summary.csv", index=False)
    log("f4", m.wall, True, f"{len(gdf)} grains; survive share median {frac.median():.2f}")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", nargs="*", help="scan_ids to include (default: all in validation_table)")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="scan_ids to leave out, e.g. 4-2_10_400 (wrong map in the archive, D25)")
    ap.add_argument("--parts", nargs="*", default=list("abcde"),
                    help="any of a b c d e f f3 f4 (f, f3, f4 are not in the default set)")
    ap.add_argument("--no-baseline", action="store_true",
                    help="Part F: skip the single-node comparison loop")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--shuffle-partitions", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=3, help="timing repeats in Parts B and D")
    ap.add_argument("--inventory", default=None,
                    help="inventory.csv from Step 1, to name phase ids in Part E "
                         "(default: <store>/../phase1_out/inventory.csv if present)")
    ap.add_argument("--eps", type=float, nargs="*", default=[0.1, 0.01, 0.001, 0.0001])
    ap.add_argument("--quantile-column", default="kam_deg")
    a = ap.parse_args()

    store = Path(a.store)
    out = Path(a.out) if a.out else store.parent / "step3_out"
    out.mkdir(parents=True, exist_ok=True)
    vt = pd.read_csv(store / "validation_table.csv")
    vt["scan_id"] = vt["scan_id"].astype(str)
    if a.only:
        missing = set(a.only) - set(vt.scan_id)
        if missing:
            raise SystemExit(f"not in validation_table: {sorted(missing)}")
        vt = vt[vt.scan_id.isin(a.only)].reset_index(drop=True)
    if a.exclude:
        vt = vt[~vt.scan_id.isin(a.exclude)].reset_index(drop=True)

    spark = start_spark(a.workers, a.shuffle_partitions)
    from pyspark.sql import functions as F

    def pts_fn():
        p = spark.read.parquet(str(store / "points"))
        p = p.where(F.col("scan_id").isin(a.only)) if a.only else p
        return p.where(~F.col("scan_id").isin(a.exclude)) if a.exclude else p

    pts = pts_fn()

    def grs_fn():                                # read only if Part C runs
        g = spark.read.parquet(str(store / "grains"))
        g = g.where(F.col("scan_id").isin(a.only)) if a.only else g
        return g.where(~F.col("scan_id").isin(a.exclude)) if a.exclude else g
    print(f"Spark {spark.version}, local[{a.workers}], shuffle partitions {a.shuffle_partitions}; "
          f"{len(vt)} map(s); output -> {out}")
    print("points schema: " + ", ".join(f"{f.name}:{f.dataType.simpleString()}" for f in pts.schema))

    inv_path = Path(a.inventory) if a.inventory else store.parent / "phase1_out" / "inventory.csv"
    runs = []

    def log(part, wall, ok, note):
        runs.append({"timestamp": datetime.now().isoformat(timespec="seconds"), "part": part,
                     "n_maps": len(vt), "workers": a.workers, "wall_s": round(wall, 2),
                     "verdict": "PASS" if ok else "CHECK", "note": note})
        print(f"  --> Part {part}: {'PASS' if ok else 'CHECK'}\n")

    steps = {
        "a": ("row counts and integrity", lambda: part_a(spark, pts, vt, out, log)),
        "b": ("partition and column pruning", lambda: part_b(spark, pts_fn, vt, store, out, log, a.repeats)),
        "c": ("per-map features reproduced in Spark", lambda: part_c(spark, pts, grs_fn(), vt, out, log)),
        "d": ("approxQuantile vs exact", lambda: part_d(spark, pts, vt, store, out, log, a.eps,
                                                        a.quantile_column, a.repeats)),
        "e": ("unresolved fraction per map and tile", lambda: part_e(spark, pts, vt, out, log, inv_path)),
        "f": ("are unresolved points missing at random? (within-map)",
              lambda: part_f(spark, pts, vt, store, out, log, not a.no_baseline)),
        "f3": ("within-grain test: local or grain-level effect?",
               lambda: part_f3(spark, pts, grs_fn(), vt, out, log)),
        "f4": ("noise or distortion? F3a matched on pattern quality",
               lambda: part_f4(spark, pts, vt, out, log)),
    }
    for p in a.parts:
        title, fn = steps[p]
        print(f"{'=' * 90}\nPART {p.upper()}  {title}\n{'=' * 90}")
        fn()
    spark.stop()

    log_path = out / "step3_runs.csv"
    prev = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    pd.concat([prev, pd.DataFrame(runs)], ignore_index=True).to_csv(log_path, index=False)
    print("SUMMARY  " + "   ".join(f"{r['part']}: {r['verdict']}" for r in runs))


if __name__ == "__main__":
    main()
