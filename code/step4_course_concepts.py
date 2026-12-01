#!/usr/bin/env python3
# =============================================================================
#  step4_course_concepts.py  --  COMP 851, Phase 1, Step 4
#  The techniques taught in Weeks 2-6, each applied to the EBSD store with a
#  measured outcome and a check that the answer is right.
#
#  Every part reuses a quantity the project already validated (per-grain GOS,
#  mean KAM, unresolved fraction), so the course technique is the variable and
#  the scientific answer is the control: if two methods disagree, one is wrong.
#
#  PART  LECTURE                              WHAT IS SHOWN ON THE EBSD DATA
#  g1    W3 Spark basics                      lazy evaluation; jobs/stages/tasks;
#                                             narrow vs wide; partitions
#  g2    W2 MapReduce, W4-5 RDD               per-grain GOS four ways: RDD groupByKey,
#                                             RDD reduceByKey (combiner), RDD
#                                             mapPartitions, DataFrame groupBy
#  g3    W5B broadcast + accumulators         grain area in um^2 via a broadcast step-size
#                                             table; NULL count via an accumulator,
#                                             including the double-count trap
#  g4    W4 Relational algebra, W5 joins      natural join pixels x processing conditions
#                                             (broadcast vs sort-merge plan), semi-join,
#                                             anti-join; condition-level table
#  g5    W4-5 caching for iterative work      repeated quantile queries, uncached vs cached
#  g6    W6 Spark SQL / Catalyst              same query as SQL string, DataFrame, RDD lambda:
#                                             plans, columns read, time
#  g7    W6 UDFs (slide: "use in your         KAM class labels: native when() vs Python UDF
#        project for comparison")             vs pandas UDF; describe(); pandas-on-Spark
#
#  USAGE (same folder as step3_queries.py, which provides the measuring tools)
#    python step4_course_concepts.py --store STORE --out OUT              # all parts
#    python step4_course_concepts.py --store STORE --out OUT --parts g2 g7
#  --demo-maps N limits the Python-heavy parts (g2, g3, g6-RDD, g7-UDF) to N maps
#  (default 4), because pushing every row through Python is exactly what the
#  lectures warn is slow. Set --demo-maps 0 for all maps.
# =============================================================================
from __future__ import annotations

import argparse
import os
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("PYARROW_IGNORE_TIMEZONE", "1")   # pandas-on-Spark asks for this before Spark starts

from step3_queries import Measured, mb, plan_text, scan_lines, start_spark

TOL = 1e-4          # deg; float32 storage vs float64 sums


def conditions_from_ids(scan_ids):
    """Processing condition from the scan_id: <schedule>_<nominal %>_<T C>.
    NOMINAL reduction only. The thesis uses ACTUAL reductions; pass
    --conditions with a reduction_actual column to replace these."""
    rows = []
    for s in scan_ids:
        m = re.fullmatch(r"(\d-\d)_(\d+)_(\d+)", s)
        rows.append({"scan_id": s,
                     "schedule": m.group(1) if m else "AR",
                     "reduction_nominal_pct": int(m.group(2)) if m else 0,
                     "temperature_C": int(m.group(3)) if m else None})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# G1  lazy evaluation, jobs / stages / tasks, narrow vs wide
# ---------------------------------------------------------------------------
def g1(spark, pts, out, rec):
    from pyspark.sql import functions as F
    t = time.perf_counter()
    chain = (pts.where(F.col("is_austenite"))
                .select("scan_id", "kam_deg", "grod_deg")
                .withColumn("kam_rad", F.radians("kam_deg"))
                .where(F.col("kam_deg") > 1.0))
    t_build = time.perf_counter() - t
    print(f"  four transformations defined in {1000 * t_build:.1f} ms -- nothing read yet (lazy)")

    m_n = Measured(spark, "g1-narrow")
    n = m_n.run(lambda: chain.count())
    print(f"  action count(): {n:,} rows, {m_n.wall:.1f} s, {m_n.stats['stages']} stage(s), "
          f"{m_n.stats['num_tasks']} tasks, shuffled {m_n.stats['shuffle_write_records']} rows "
          "(filters/selects are narrow; the global count only exchanges one partial count per task)")
    m_w = Measured(spark, "g1-wide")
    m_w.run(lambda: chain.groupBy("scan_id").count().collect())
    print(f"  + groupBy(scan_id) (wide):     {m_w.wall:.1f} s, {m_w.stats['stages']} stages, "
          f"{m_w.stats['num_tasks']} tasks, shuffled {m_w.stats['shuffle_write_records']} rows")
    print(f"  input partitions: {pts.rdd.getNumPartitions()} (Spark packs the store's files into "
          "read tasks; one task = one partition = one core at a time)")
    rec("g1", "lazy evaluation", "build time of 4 transformations (ms)", round(1000 * t_build, 2))
    rec("g1", "action / narrow", "wall s; stages; tasks",
        f"{m_n.wall:.2f}; {m_n.stats['stages']}; {m_n.stats['num_tasks']}")
    rec("g1", "wide transformation", "wall s; stages; tasks; shuffled rows",
        f"{m_w.wall:.2f}; {m_w.stats['stages']}; {m_w.stats['num_tasks']}; {m_w.stats['shuffle_write_records']}")
    return True


# ---------------------------------------------------------------------------
# G2  MapReduce on RDDs: per-grain GOS four ways
# ---------------------------------------------------------------------------
def g2(spark, pts_demo, grs_demo, out, rec):
    """GOS of a grain = mean GROD of its pixels: a key-value MapReduce with
    key (scan_id, grain_id) and value GROD. Week 3's average-age example,
    with pixels instead of people."""
    from pyspark.sql import functions as F
    base = pts_demo.where(F.col("grain_id") >= 0).select("scan_id", "grain_id", "grod_deg")
    kv = lambda: base.rdd.map(lambda r: ((r[0], r[1]), r[2]))      # map: pixel -> (key, value)

    def by_group_list():
        return kv().groupByKey().mapValues(list).mapValues(lambda v: (sum(v) / len(v), len(v))).collect()

    def by_reduce():                                                 # combiner: (sum, count) before shuffle
        return (kv().mapValues(lambda v: (v, 1))
                .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
                .mapValues(lambda s: (s[0] / s[1], s[1])).collect())

    def by_partitions():                                             # explicit per-partition dictionary
        def part(rows):
            acc = {}
            for k, v in rows:
                s = acc.get(k)
                acc[k] = (v, 1) if s is None else (s[0] + v, s[1] + 1)
            return iter(acc.items())
        return (kv().mapPartitions(part)
                .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
                .mapValues(lambda s: (s[0] / s[1], s[1])).collect())

    def by_dataframe():
        return (base.groupBy("scan_id", "grain_id")
                .agg(F.avg("grod_deg").alias("gos"), F.count(F.lit(1)).alias("n"))
                .collect())

    ref = grs_demo.select("scan_id", "grain_id", "gos_deg", "n_px").toPandas()
    ref_idx = ref.set_index(["scan_id", "grain_id"])
    methods = [("RDD groupByKey (no combiner)", by_group_list),
               ("RDD reduceByKey (combiner)", by_reduce),
               ("RDD mapPartitions + reduceByKey", by_partitions),
               ("DataFrame groupBy().agg()", by_dataframe)]
    rows, ok = [], True
    for label, fn in methods:
        m = Measured(spark, "g2")
        res = m.run(fn)
        if label.startswith("DataFrame"):
            got = pd.DataFrame([(r[0], r[1], r[2], r[3]) for r in res], columns=["scan_id", "grain_id", "gos", "n"])
        else:
            got = pd.DataFrame([(k[0], k[1], v[0], v[1]) for k, v in res], columns=["scan_id", "grain_id", "gos", "n"])
        j = got.set_index(["scan_id", "grain_id"]).join(ref_idx, how="outer")
        dmax = float((j.gos - j.gos_deg).abs().max(skipna=False))
        npx_ok = bool((j.n == j.n_px).all())
        good = dmax < TOL and npx_ok
        ok &= good
        rows.append({"method": label, "grains": len(got), "wall_s": round(m.wall, 2),
                     "shuffled_mib": mb(m.stats["shuffle_write_bytes"]),
                     "stages": m.stats["stages"], "tasks": m.stats["num_tasks"],
                     "max_abs_dGOS_vs_grains_table": dmax, "pixel_counts_match": npx_ok})
        print(f"  {label:<34} {m.wall:6.1f} s   shuffled {mb(m.stats['shuffle_write_bytes']):>8} MiB   "
              f"max|dGOS| {dmax:.1e}   {'ok' if good else 'MISMATCH'}")
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "g2_gos_four_ways.csv", index=False)
    n_px = base.count()
    print(f"  input: {n_px:,} grain pixels, {len(ref):,} grains. Compare shuffled MiB, not rows: "
          "Python RDDs shuffle pickled BATCHES, so Spark's record count is not a row count")
    for _, r in tab.iterrows():
        rec("g2", r["method"], "wall s; shuffled MiB", f"{r['wall_s']}; {r['shuffled_mib']}")
    return ok


# ---------------------------------------------------------------------------
# G3  broadcast variable + accumulator
# ---------------------------------------------------------------------------
def g3(spark, pts_demo, grs_demo, vt, out, rec):
    from pyspark.sql import functions as F
    sc = spark.sparkContext
    base = pts_demo.select("scan_id", "grain_id", "grod_deg")

    # (1) BROADCAST: step size per map, a read-only lookup sent once per executor,
    #     used to turn pixel counts into grain areas in um^2
    step_bc = sc.broadcast(dict(zip(vt.scan_id, vt.step_um.astype(float))))

    def area_partition(rows):
        st, acc = step_bc.value, {}
        for sid, gid, _ in rows:
            if gid is not None and gid >= 0:
                acc[(sid, gid)] = acc.get((sid, gid), 0) + 1
        return iter(((k, n * st[k[0]] ** 2) for k, n in acc.items()))

    m = Measured(spark, "g3")
    areas = m.run(lambda: base.rdd.mapPartitions(area_partition).reduceByKey(lambda x, y: x + y).collect())
    got = pd.DataFrame([(k[0], k[1], v) for k, v in areas], columns=["scan_id", "grain_id", "area_um2"])
    ref = grs_demo.select("scan_id", "grain_id", "area_um2").toPandas()
    j = got.merge(ref, on=["scan_id", "grain_id"], how="outer", suffixes=("", "_store"))
    rel = float(((j.area_um2 - j.area_um2_store).abs() / j.area_um2_store).max(skipna=False))

    # (2) ACCUMULATOR: count NULL-GROD rows while the data pass happens anyway.
    #     The lecture warns that repeating the action grows the accumulator: an
    #     uncached RDD is recomputed by every action, so its updates run again.
    #     (A shuffle in between would hide this, because Spark reuses shuffle
    #     output -- so the demonstration uses a narrow map only.)
    expected = base.where(F.col("grod_deg").isNull()).count()
    acc = sc.accumulator(0)

    def tag(r):
        if r[2] is None:
            acc.add(1)
        return r

    plain = base.rdd.map(tag)
    plain.count(); plain.count()
    twice = acc.value
    acc.value = 0
    cached = base.rdd.map(tag).cache()
    cached.count(); cached.count()
    once = acc.value
    cached.unpersist()

    ok = rel < 1e-6 and twice == 2 * expected and once == expected
    print(f"  broadcast step-size table -> area of {len(got):,} grains in {m.wall:.1f} s; max relative "
          f"difference vs grains table {rel:.1e}")
    print(f"  accumulator, NULL GROD rows (expected {expected:,}): two actions on an uncached RDD -> "
          f"{twice:,} ({twice / max(expected, 1):.0f}x: recomputed, counted again); same two actions "
          f"after cache() -> {once:,}")
    rec("g3", "broadcast variable", "max relative area difference vs grains table", f"{rel:.1e}")
    rec("g3", "accumulator", "uncached 2 actions / cached 2 actions / expected", f"{twice} / {once} / {expected}")
    return ok


# ---------------------------------------------------------------------------
# G4  relational algebra: joins with the processing-condition table
# ---------------------------------------------------------------------------
def g4(spark, pts, vt, cond, out, rec):
    from pyspark.sql import functions as F
    cdf = spark.createDataFrame(cond)

    def q(hint):
        # Spark 4.0 cannot estimate the size of a table made from pandas (it is
        # treated as unknown = huge), so it never broadcasts it automatically --
        # first Colab run: both variants silently became sort-merge joins. The
        # broadcast is therefore REQUESTED with a hint and then VERIFIED in the plan.
        right = F.broadcast(cdf) if hint else cdf
        return (pts.join(right, "scan_id")                     # natural join on the common attribute
                .groupBy("schedule", "reduction_nominal_pct", "temperature_C")
                .agg(F.count(F.lit(1)).alias("n_points"),
                     F.avg(F.when(F.col("is_austenite"), F.col("kam_deg"))).alias("mean_kam_deg"),
                     F.avg("grod_deg").alias("mean_grod_deg"),
                     F.avg((F.col("phase") == 0).cast("double")).alias("frac_unindexed"),
                     F.countDistinct("scan_id").alias("n_maps")))

    variants = (("broadcast hash join", True, "BroadcastHashJoin"),
                ("sort-merge join", False, "SortMergeJoin"))
    aqe = spark.conf.get("spark.sql.adaptive.enabled")
    thr = spark.conf.get("spark.sql.autoBroadcastJoinThreshold")
    spark.conf.set("spark.sql.adaptive.enabled", "false")      # clean, comparable plans
    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")  # nothing broadcast unless hinted
    res, walls, plan_ok = {}, {v[0]: [] for v in variants}, True
    try:
        for _ in range(2):                                       # round-robin: neither always runs first
            for label, hint, expect in variants:
                df = q(hint)
                kind = next((ln.strip() for ln in plan_text(df, "simple").splitlines() if "Join" in ln), "?")
                plan_ok &= expect in kind
                m = Measured(spark, "g4")
                tab = m.run(lambda: df.toPandas())
                walls[label].append(m.wall)
                res[label] = (m, tab, kind)
        for label, _, _ in variants:
            m, _, kind = res[label]
            print(f"  {label:<20} median {statistics.median(walls[label]):6.1f} s   shuffled "
                  f"{m.stats['shuffle_write_records']:>11,} rows / {mb(m.stats['shuffle_write_bytes'])} MiB   "
                  f"plan: {kind[:55]}")
    finally:
        spark.conf.set("spark.sql.adaptive.enabled", aqe)
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", thr)
    print(f"  plans are the intended join types: {plan_ok}")
    a, b = res["broadcast hash join"][1], res["sort-merge join"][1]
    key = ["schedule", "reduction_nominal_pct", "temperature_C"]
    a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
    same = np.allclose(a[["mean_kam_deg", "mean_grod_deg"]], b[["mean_kam_deg", "mean_grod_deg"]], atol=1e-9)
    a.to_csv(out / "g4_condition_table.csv", index=False)

    primary = cond[(cond.temperature_C.fillna(0) >= 800) | (cond.schedule == "AR")][["scan_id"]]
    pdf = spark.createDataFrame(primary)
    n_semi = pts.join(pdf, "scan_id", "left_semi").count()          # rows of maps in the primary set
    n_isin = pts.where(F.col("scan_id").isin(list(primary.scan_id))).count()
    anti = spark.createDataFrame(vt[["scan_id"]]).join(
        pts.select("scan_id").distinct(), "scan_id", "left_anti").count()
    print(f"  semi-join (pixels of maps in the primary set, D11): {n_semi:,} rows = isin() filter {n_isin:,}")
    print(f"  anti-join (maps in validation_table with no pixels in the store): {anti}")
    print(f"  condition table: {len(a)} conditions -> g4_condition_table.csv "
          "(NOMINAL reductions; join actual reductions before any modelling)")
    ok = plan_ok and same and n_semi == n_isin and anti == 0
    rec("g4", "broadcast vs sort-merge join", "median wall s; shuffled rows",
        "; ".join(f"{k}: {statistics.median(walls[k]):.2f} s, {v[0].stats['shuffle_write_records']} rows"
                  for k, v in res.items()))
    rec("g4", "semi-join / anti-join", "rows; missing maps", f"{n_semi}; {anti}")
    return ok


# ---------------------------------------------------------------------------
# G5  caching for iterative work
# ---------------------------------------------------------------------------
def g5(spark, pts, out, rec, repeats=3):
    from pyspark.sql import functions as F
    probs, eps = [0.05, 0.25, 0.5, 0.75, 0.95], 0.001
    sel = lambda: pts.where(F.col("is_austenite") & F.col("kam_deg").isNotNull()).select("kam_deg")
    plain = sel()
    for _ in range(2):                                    # warm-up: JVM code generation, file cache
        plain.approxQuantile("kam_deg", probs, eps)
    t_plain = []
    for _ in range(repeats):
        t = time.perf_counter(); plain.approxQuantile("kam_deg", probs, eps); t_plain.append(time.perf_counter() - t)
    cached = sel().cache()
    t = time.perf_counter(); n = cached.count(); t_fill = time.perf_counter() - t
    t_cached = []
    for _ in range(repeats):
        t = time.perf_counter(); cached.approxQuantile("kam_deg", probs, eps); t_cached.append(time.perf_counter() - t)
    mem = None
    try:
        import json, urllib.request
        sc = spark.sparkContext
        with urllib.request.urlopen(f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/storage/rdd", timeout=10) as r:
            mem = sum(x.get("memoryUsed", 0) for x in json.loads(r.read()))
    except Exception:
        pass
    cached.unpersist()
    print(f"  {n:,} austenite KAM values; {repeats} quantile queries each")
    print(f"  uncached: {', '.join(f'{x:.1f}' for x in t_plain)} s   (every query re-reads the files)")
    print(f"  cache fill (first action): {t_fill:.1f} s; cached queries: "
          f"{', '.join(f'{x:.1f}' for x in t_cached)} s; cache size {mb(mem)} MiB in memory")
    rec("g5", "cache()", "median uncached s; fill s; median cached s; cache MiB",
        f"{statistics.median(t_plain):.2f}; {t_fill:.2f}; {statistics.median(t_cached):.2f}; {mb(mem)}")
    return True


# ---------------------------------------------------------------------------
# G6  Spark SQL / Catalyst: one question, three APIs
# ---------------------------------------------------------------------------
def g6(spark, pts, pts_demo, demo_ids, out, rec):
    from pyspark.sql import functions as F
    one = demo_ids[0]
    pts_demo.createOrReplaceTempView("points_demo")
    # builders, not objects: re-running the SAME DataFrame lets Spark reuse its
    # shuffle output and skip the read (seen in testing: 0 rows read on a repeat)
    sql = lambda: spark.sql(f"SELECT avg(kam_deg) AS k FROM points_demo WHERE scan_id = '{one}' AND is_austenite")
    dfq = lambda: pts_demo.where((F.col("scan_id") == one) & F.col("is_austenite")).agg(F.avg("kam_deg").alias("k"))
    p_sql, p_df = plan_text(sql()), plan_text(dfq())
    norm = lambda p: re.sub(r"plan_id=\d+", "plan_id=", re.sub(r"#\d+", "#", p))   # ids differ, structure must not
    same_plan = norm(p_sql) == norm(p_df)
    dfq().collect()                                         # warm-up, discarded (first query pays JVM start-up)
    rows = []
    for label, fn, plan in (
            ("Spark SQL string", lambda: sql().collect()[0][0], p_sql),
            ("DataFrame API", lambda: dfq().collect()[0][0], p_df),
            ("RDD + Python lambda", lambda: pts_demo.rdd
                .filter(lambda r: r["scan_id"] == one and r["is_austenite"] and r["kam_deg"] is not None)
                .map(lambda r: r["kam_deg"]).mean(), None)):
        m = Measured(spark, "g6")
        v = m.run(fn)
        rs = next((ln for ln in scan_lines(plan) if ln.startswith("ReadSchema")), "") if plan else \
            "(opaque lambda: every column of every row goes to Python)"
        rows_read = m.stats["input_records"]                 # stage metric: works for RDD and DataFrame
        rows.append({"api": label, "value": v, "wall_s": round(m.wall, 2), "rows_read": rows_read,
                     "read_schema": rs})
        print(f"  {label:<22} mean KAM {v:.6f}   {m.wall:6.1f} s   rows read {rows_read or 0:>10,}   {rs[:70]}")
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "g6_three_apis.csv", index=False)
    vals = tab.value.to_numpy(float)
    ok = same_plan and np.allclose(vals, vals[0], atol=1e-6)
    print(f"  SQL string and DataFrame compile to the same physical plan: {same_plan}")
    rec("g6", "SQL vs DataFrame vs RDD", "wall s", "; ".join(f"{r.api}: {r.wall_s}" for r in tab.itertuples()))
    return ok


# ---------------------------------------------------------------------------
# G7  UDFs vs native functions; describe(); pandas-on-Spark
# ---------------------------------------------------------------------------
def g7(spark, pts_demo, out, rec):
    """Label austenite pixels by KAM class. Thresholds 0.5 and 2.0 deg are
    ILLUSTRATIVE (a compute benchmark), not a proposed classification."""
    from pyspark.sql import functions as F
    from pyspark.sql.functions import pandas_udf, udf
    from pyspark.sql.types import StringType
    a = pts_demo.where(F.col("is_austenite") & F.col("kam_deg").isNotNull())

    native = F.when(F.col("kam_deg") < 0.5, "low").when(F.col("kam_deg") < 2.0, "mid").otherwise("high")

    @udf(StringType())
    def py_cls(k):
        return "low" if k < 0.5 else ("mid" if k < 2.0 else "high")

    @pandas_udf(StringType())
    def pd_cls(k: pd.Series) -> pd.Series:
        return pd.Series(np.where(k < 0.5, "low", np.where(k < 2.0, "mid", "high")))

    methods = (("native when/otherwise", native), ("Python UDF (row at a time)", py_cls("kam_deg")),
               ("pandas UDF (Arrow batches)", pd_cls("kam_deg")))
    run = lambda e: a.select(e.alias("cls")).groupBy("cls").count().toPandas()
    run(native)                                            # warm-up, discarded
    walls, results = {lab: [] for lab, _ in methods}, {}
    for _ in range(3):                                     # round-robin: no method always runs first
        for label, expr in methods:
            m = Measured(spark, "g7")
            r = m.run(lambda: run(expr))
            walls[label].append(m.wall)
            results[label] = r.set_index("cls")["count"].sort_index()
    rows = []
    for label, _ in methods:
        w = statistics.median(walls[label])
        rows.append({"method": label, "wall_s": round(w, 2)})
        print(f"  {label:<28} median {w:6.2f} s   " + "  ".join(f"{k} {v:,}" for k, v in results[label].items()))
    base = list(results.values())[0]
    same = all(base.equals(v) for v in results.values())
    pd.DataFrame(rows).to_csv(out / "g7_udf_vs_native.csv", index=False)
    d = pts_demo.where(F.col("is_austenite")).describe("kam_deg", "grod_deg").toPandas()
    print("  describe():\n    " + d.to_string(index=False).replace("\n", "\n    "))
    ansi = spark.conf.get("spark.sql.ansi.enabled")
    try:
        # pandas-on-Spark in Spark 4.0 is documented to need ANSI mode off; first
        # Colab run failed with ANSI on (the Spark 4 default)
        spark.conf.set("spark.sql.ansi.enabled", "false")
        ps_df = pts_demo.groupBy("scan_id").agg(F.avg("kam_deg").alias("mean_kam")).pandas_api()
        print("  pandas-on-Spark, .loc[mean_kam > 1.5]:\n    "
              + ps_df.loc[ps_df.mean_kam > 1.5].to_pandas().to_string(index=False).replace("\n", "\n    "))
    except Exception as e:                                  # optional extra; never fail the part on it
        print(f"  (pandas-on-Spark skipped: {type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''})")
    finally:
        spark.conf.set("spark.sql.ansi.enabled", ansi)
    rec("g7", "UDF vs native", "wall s", "; ".join(f"{r['method']}: {r['wall_s']}" for r in rows))
    return same


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--parts", nargs="*", default=["g1", "g2", "g3", "g4", "g5", "g6", "g7"])
    ap.add_argument("--demo-maps", type=int, default=4, help="maps for the Python-heavy parts; 0 = all")
    ap.add_argument("--conditions", default=None,
                    help="CSV with scan_id, schedule, reduction_nominal_pct, temperature_C "
                         "(optionally reduction_actual_pct); default: parsed from scan_id")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    store = Path(a.store)
    out = Path(a.out) if a.out else store.parent / "step4_out"
    out.mkdir(parents=True, exist_ok=True)
    vt = pd.read_csv(store / "validation_table.csv")
    vt["scan_id"] = vt.scan_id.astype(str)
    cond = pd.read_csv(a.conditions) if a.conditions else conditions_from_ids(vt.scan_id)
    spark = start_spark(a.workers, 16)
    from pyspark.sql import functions as F
    pts = spark.read.parquet(str(store / "points"))
    grs = spark.read.parquet(str(store / "grains")) if (store / "grains").exists() else None
    pool = vt[vt.step_um == 3.0] if (vt.step_um == 3.0).any() else vt
    demo_ids = sorted(pool.scan_id)[: a.demo_maps] if a.demo_maps else sorted(vt.scan_id)
    pts_demo = pts.where(F.col("scan_id").isin(demo_ids))
    grs_demo = grs.where(F.col("scan_id").isin(demo_ids)) if grs is not None else None
    print(f"Spark {spark.version}, local[{a.workers}]; {len(vt)} maps; demo maps for Python-heavy "
          f"parts: {', '.join(demo_ids) if len(demo_ids) <= 6 else f'{len(demo_ids)} maps'}")

    log = []

    def rec(part, technique, metric, value):
        log.append({"timestamp": datetime.now().isoformat(timespec="seconds"), "part": part,
                    "technique": technique, "metric": metric, "value": value})

    parts = {
        "g1": ("W3: lazy evaluation, jobs/stages/tasks, narrow vs wide", lambda: g1(spark, pts, out, rec)),
        "g2": ("W2/W4-5: MapReduce on RDDs -- per-grain GOS four ways", lambda: g2(spark, pts_demo, grs_demo, out, rec)),
        "g3": ("W5B: broadcast variable and accumulator", lambda: g3(spark, pts_demo, grs_demo, vt, out, rec)),
        "g4": ("W4 relational algebra / W5 joins", lambda: g4(spark, pts, vt, cond, out, rec)),
        "g5": ("W4-5: caching for iterative queries", lambda: g5(spark, pts, out, rec)),
        "g6": ("W6: Spark SQL vs DataFrame vs RDD (Catalyst)", lambda: g6(spark, pts, pts_demo, demo_ids, out, rec)),
        "g7": ("W6: UDF vs native functions; describe(); pandas-on-Spark", lambda: g7(spark, pts_demo, out, rec)),
    }
    verdicts = {}
    for p in a.parts:
        title, fn = parts[p]
        print(f"{'=' * 90}\n{p.upper()}  {title}\n{'=' * 90}")
        if p in ("g2", "g3") and grs is None:
            print("  needs the grains table -- copy STORE/grains next to points"); verdicts[p] = "SKIP"; continue
        ok = fn()
        verdicts[p] = "PASS" if ok else "CHECK"
        print(f"  --> {p}: {verdicts[p]}\n")
    spark.stop()
    f = out / "step4_runs.csv"
    prev = pd.read_csv(f) if f.exists() else pd.DataFrame()
    pd.concat([prev, pd.DataFrame(log)], ignore_index=True).to_csv(f, index=False)
    print("SUMMARY  " + "   ".join(f"{k}: {v}" for k, v in verdicts.items()))


if __name__ == "__main__":
    main()
