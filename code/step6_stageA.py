#!/usr/bin/env python3
# =============================================================================
#  step6_stageA.py  --  COMP 851, Stage A: local deformation states by k-means
#
#  Three modes, run in this order:
#    sweep   choose k: k-means for k = 2..12 on a BALANCED sample (same number of
#            points from every map), several random starts per k, for two feature
#            sets (with and without pattern quality). Reports for each k: fit cost,
#            silhouette, stability across starts (adjusted Rand index), time.
#    fit     fit the chosen k on ALL points, label every point (input for Stage B),
#            describe each state in natural units, compare the two feature sets.
#    sizeup  first scalability measurement: the same k-means work (fixed k, fixed
#            number of iterations) on 5, 10, 20, 40 maps on the same machine.
#
#  Features (from step5_features.py): kam_deg, log GROD, log GOS, log_ecd,
#  d_gb_norm, bc_pct, mad_pct. GROD and GOS are log-transformed (strongly skewed;
#  k-means is pulled by extreme values); then everything is standardised.
#
#  Course techniques (logged to stageA_catalogue.csv):
#    stratified sampling (sampleBy, narrow), StandardScaler (one pass, partial
#    sums combined), KMeans (every iteration = map points to nearest centre,
#    combine per-centre sums and counts per partition, reduce to new centres,
#    broadcast centres for the next iteration), caching (k-means re-reads the
#    data every iteration), ClusteringEvaluator (silhouette).
#
#  USAGE
#    python step6_stageA.py --features /content/features --out {BASE}/stageA_out --mode sweep
#    python step6_stageA.py --features /content/features --out {BASE}/stageA_out --mode fit --k 4 --sets noq
#    python step6_stageA.py --features /content/features --out {BASE}/stageA_out --mode sizeup --k 4 --sets noq
#  Always add: --exclude 4-2_10_400
# =============================================================================
from __future__ import annotations

import argparse
import itertools
import statistics
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from step3_queries import Measured

FULL = ["kam_deg", "log_grod", "log_gos", "log_ecd", "d_gb_norm", "bc_pct", "mad_pct"]
NOQ = ["kam_deg", "log_grod", "log_gos", "log_ecd", "d_gb_norm"]          # without pattern quality
SETS = {"full": FULL, "noq": NOQ}
RAW = ["kam_deg", "grod_deg", "gos_deg", "ecd_um", "d_gb_norm", "bc_pct", "mad_pct", "d_un_um"]
EPS = 0.1                                                                  # deg, offset inside the log


def start(workers, mem):
    from pyspark.sql import SparkSession
    s = (SparkSession.builder.master(f"local[{workers}]").appName("stageA")
         .config("spark.driver.memory", mem).config("spark.sql.shuffle.partitions", "16")
         .config("spark.ui.showConsoleProgress", "false")
         .config("spark.ui.retainedJobs", "100000").config("spark.ui.retainedStages", "100000")
         .config("spark.sql.ui.retainedExecutions", "100000").getOrCreate())
    s.sparkContext.setLogLevel("ERROR")
    return s


def load(spark, path, exclude):
    from pyspark.sql import functions as F
    f = spark.read.parquet(path)
    if exclude:
        f = f.where(~F.col("scan_id").isin(exclude))
    return (f.withColumn("log_grod", F.log(F.col("grod_deg") + EPS))
             .withColumn("log_gos", F.log(F.col("gos_deg") + EPS)))


def assemble_scale(df, cols, fit_on=None):
    """VectorAssembler + StandardScaler (mean 0, sd 1). Scaler fitted on fit_on
    (default: df itself) so that sample and full data share one scaling."""
    from pyspark.ml.feature import StandardScaler, VectorAssembler
    va = VectorAssembler(inputCols=cols, outputCol="raw_v")
    sc = StandardScaler(inputCol="raw_v", outputCol="features", withMean=True, withStd=True)
    scaler = sc.fit(va.transform(fit_on if fit_on is not None else df))
    return scaler.transform(va.transform(df)).drop("raw_v"), scaler


def balanced_sample(df, per_map, seed=7):
    counts = {r["scan_id"]: r["count"] for r in df.groupBy("scan_id").count().collect()}
    frac = {k: min(1.0, per_map / v) for k, v in counts.items()}
    return df.sampleBy("scan_id", fractions=frac, seed=seed), counts


def catalogue(out, rows):
    p = out / "stageA_catalogue.csv"
    new = pd.DataFrame(rows)
    (pd.concat([pd.read_csv(p), new]).drop_duplicates("task") if p.exists() else new).to_csv(p, index=False)


def save_sweep(out, rows):
    """Append this run's rows to stageA_sweep.csv (earlier runs kept, same k replaced)."""
    p = out / "stageA_sweep.csv"
    new = pd.DataFrame(rows)
    tab = pd.concat([pd.read_csv(p), new]) if p.exists() else new
    tab = tab.drop_duplicates(["features", "k"], keep="last").sort_values(["features", "k"])
    tab["cost_drop_pct"] = tab.groupby("features").cost_best.pct_change().mul(-100).round(1)
    tab.to_csv(p, index=False)


# ---------------------------------------------------------------------------
def mode_sweep(spark, f, out, a):
    from pyspark import StorageLevel
    from pyspark.ml.clustering import KMeans
    from pyspark.ml.evaluation import ClusteringEvaluator
    from sklearn.metrics import adjusted_rand_score

    samp, counts = balanced_sample(f, a.per_map)
    samp = samp.persist(StorageLevel.MEMORY_AND_DISK)
    n = samp.count()
    print(f"  balanced sample: {n:,} points from {len(counts)} maps (target {a.per_map:,} per map)")
    rows = []
    for name in a.sets:
        cols = SETS[name]
        data, _ = assemble_scale(samp, cols)
        data = data.select("scan_id", "features").persist(StorageLevel.MEMORY_AND_DISK)
        data.count()
        evalset = data.sample(fraction=min(1.0, a.eval_n / n), seed=11).persist()
        ev = evalset.count()
        print(f"  feature set '{name}' ({len(cols)} features: {', '.join(cols)}); stability on {ev:,} points")
        for k in range(a.kmin, a.kmax + 1):
            costs, sils, labels, walls, iters = [], [], [], [], []
            for s in range(a.restarts):
                km = KMeans(k=k, seed=100 + s, maxIter=a.max_iter, featuresCol="features")
                t = time.perf_counter()
                model = km.fit(data)
                walls.append(time.perf_counter() - t)
                costs.append(model.summary.trainingCost)
                iters.append(model.summary.numIter)
                pred = model.transform(evalset)
                labels.append(np.array([r[0] for r in pred.select("prediction").collect()]))
                if s == 0:
                    sils.append(ClusteringEvaluator(featuresCol="features").evaluate(model.transform(data)))
            ari = [adjusted_rand_score(x, y) for x, y in itertools.combinations(labels, 2)]
            r = {"features": name, "k": k, "cost_best": min(costs), "cost_per_point": min(costs) / n,
                 "silhouette": sils[0], "ari_mean": float(np.mean(ari)) if ari else np.nan,
                 "ari_min": float(np.min(ari)) if ari else np.nan, "iters_max": max(iters),
                 "fit_s_median": round(statistics.median(walls), 2)}
            rows.append(r)
            print(f"    k={k:>2}  cost/pt {r['cost_per_point']:.4f}  silhouette {r['silhouette']:.3f}  "
                  f"stability ARI {r['ari_mean']:.3f} (min {r['ari_min']:.3f})  iters {r['iters_max']:>3}  "
                  f"{r['fit_s_median']:.1f} s/fit", flush=True)
            save_sweep(out, rows)                      # written after every k: a disconnect loses nothing
        data.unpersist(); evalset.unpersist()
    save_sweep(out, rows)
    print("  -> stageA_sweep.csv. Choose k where the cost stops dropping steeply (elbow), silhouette is not")
    print("     collapsing, and stability ARI stays high (>= 0.9 means the same states come back every time).")
    catalogue(out, [
        {"task": "balanced sample", "pattern": "narrow (per-partition filter)", "api": "sampleBy",
         "why": "every map contributes equally to choosing k"},
        {"task": "standardisation", "pattern": "MapReduce with combiner", "api": "StandardScaler",
         "why": "means and SDs from partial sums in one pass"},
        {"task": "k-means iteration", "pattern": "MapReduce with combiner + broadcast",
         "api": "pyspark.ml KMeans", "why": "each point mapped to nearest centre; per-centre sums combined; "
                                            "new centres broadcast"},
        {"task": "repeated passes", "pattern": "caching", "api": "persist(MEMORY_AND_DISK)",
         "why": "k-means reads the data every iteration"},
        {"task": "silhouette", "pattern": "aggregation", "api": "ClusteringEvaluator", "why": "cluster quality"},
    ])


# ---------------------------------------------------------------------------
def mode_fit(spark, f, out, a):
    from pyspark import StorageLevel
    from pyspark.ml.clustering import KMeans
    from pyspark.sql import functions as F
    from sklearn.metrics import adjusted_rand_score

    preds = {}
    for name in a.sets:
        cols = SETS[name]
        data, _ = assemble_scale(f, cols)
        data = data.persist(StorageLevel.MEMORY_AND_DISK)
        n = data.count()
        km = KMeans(k=a.k, seed=100, maxIter=a.max_iter, featuresCol="features", predictionCol="state")
        m = Measured(spark, f"fit-{name}")
        model = m.run(lambda: km.fit(data))
        print(f"  '{name}': k={a.k} fitted on {n:,} points in {m.wall:.1f} s ({model.summary.numIter} iterations)")
        lab = model.transform(data).drop("features")
        # order states by mean GROD so that state 0 = least deformed, for every feature set
        order = (lab.groupBy("state").agg(F.avg("grod_deg").alias("g")).orderBy("g").toPandas())
        remap = {int(s): i for i, s in enumerate(order.state)}
        mapping = F.create_map(*[x for kv in remap.items() for x in (F.lit(kv[0]), F.lit(kv[1]))])
        lab = lab.withColumn("state", mapping[F.col("state")])
        prof = (lab.groupBy("state").agg(F.count(F.lit(1)).alias("n_points"), *[F.avg(c).alias(c) for c in RAW])
                .orderBy("state").toPandas())
        prof["share_pct"] = 100 * prof.n_points / prof.n_points.sum()
        prof.to_csv(out / f"stageA_profiles_{name}_k{a.k}.csv", index=False)
        print("    state profiles (means in natural units; ordered by GROD):\n      "
              + prof[["state", "share_pct"] + RAW].round(3).to_string(index=False).replace("\n", "\n      "))
        dest = Path(a.labels) / f"{name}_k{a.k}"
        m2 = Measured(spark, f"labels-{name}")
        m2.run(lambda: lab.select("scan_id", "tile_id", "ix", "iy", "grain_id", "state", "edge_grain")
               .write.mode("overwrite").partitionBy("scan_id").parquet(str(dest)))
        print(f"    labels for every point written to {dest} in {m2.wall:.1f} s")
        pd.DataFrame(model.clusterCenters(), columns=cols).assign(raw_state=range(a.k)).to_csv(
            out / f"stageA_centres_{name}_k{a.k}.csv", index=False)
        preds[name] = lab.select("scan_id", "ix", "iy", "state")
        data.unpersist()
    if len(preds) == 2:
        a_, b_ = list(preds)
        j = preds[a_].join(preds[b_].withColumnRenamed("state", "state_b"), ["scan_id", "ix", "iy"])
        s = j.sample(fraction=min(1.0, 300_000 / max(1, j.count())), seed=3).toPandas()
        ari = adjusted_rand_score(s.state, s.state_b)
        ct = pd.crosstab(s.state, s.state_b, normalize="index").round(2)
        ct.to_csv(out / f"stageA_compare_k{a.k}.csv")
        print(f"  '{a_}' vs '{b_}' labels: adjusted Rand index {ari:.3f} on {len(s):,} points "
              f"(1 = identical states; low = pattern quality changes the states)")
        print("    row = state with pattern quality, columns = state without; values = share of row\n      "
              + ct.to_string().replace("\n", "\n      "))


# ---------------------------------------------------------------------------
def mode_sizeup(spark, f, out, a):
    from pyspark import StorageLevel
    from pyspark.ml.clustering import KMeans
    from pyspark.sql import functions as F

    maps = sorted(r[0] for r in f.select("scan_id").distinct().collect())
    rng = np.random.default_rng(5)
    order = list(rng.permutation(maps))
    sizes = [s for s in a.sizes if s <= len(order)]
    cols = SETS[a.sets[0]]
    _, scaler_src = assemble_scale(f, cols)                 # one scaling for all sizes
    rows, warmed = [], False
    for m_ in sizes:
        sub = f.where(F.col("scan_id").isin(order[:m_]))
        from pyspark.ml.feature import VectorAssembler
        data = scaler_src.transform(VectorAssembler(inputCols=cols, outputCol="raw_v").transform(sub)) \
            .select("features").persist(StorageLevel.MEMORY_AND_DISK)
        n = data.count()                                       # materialise the cache: time the fit only
        if not warmed:                                         # first k-means pays JVM warm-up: discard it
            KMeans(k=a.k, seed=99, maxIter=3, featuresCol="features").fit(data)
            warmed = True
        walls, per_iter, its = [], [], []
        for r in range(a.repeats):
            km = KMeans(k=a.k, seed=100 + r, maxIter=a.size_iter, tol=0.0, featuresCol="features")
            mm = Measured(spark, f"sizeup-{m_}-{r}")
            model = mm.run(lambda: km.fit(data))
            walls.append(mm.wall)
            its.append(model.summary.numIter)
            per_iter.append(mm.wall / max(1, model.summary.numIter))
        rows.append({"maps": m_, "points": n, "iterations": statistics.median(its),
                     "fit_s_median": statistics.median(walls), "s_per_iter": statistics.median(per_iter),
                     "fit_s_all": walls})
        print(f"  {m_:>2} maps  {n:>11,} points  iterations {its}  median {statistics.median(walls):.1f} s  "
              f"= {statistics.median(per_iter):.3f} s/iteration")
        data.unpersist()
    t = pd.DataFrame(rows)
    t["data_ratio"] = t.points / t.points.iloc[0]
    # k-means may stop early when the centres stop moving, so iteration counts can
    # differ between sizes; the comparable unit of work is one iteration.
    t["sizeup"] = t.s_per_iter / t.s_per_iter.iloc[0]
    t["sizeup_per_data"] = t.sizeup / t.data_ratio
    t.to_csv(out / f"stageA_sizeup_k{a.k}.csv", index=False)
    print("  sizeup Z(m) = time per iteration on m x data / on data, same cores;")
    print("  ideal: Z grows no faster than the data ratio (sizeup_per_data <= 1)")
    print("    " + t[["maps", "points", "data_ratio", "s_per_iter", "sizeup", "sizeup_per_data"]]
          .round(3).to_string(index=False).replace("\n", "\n    "))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["sweep", "fit", "sizeup"], required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--kmin", type=int, default=2)
    ap.add_argument("--kmax", type=int, default=12)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--max-iter", type=int, default=50)
    ap.add_argument("--per-map", type=int, default=25_000, help="sweep: points per map in the balanced sample")
    ap.add_argument("--eval-n", type=int, default=100_000, help="sweep: points used for the stability (ARI) check")
    ap.add_argument("--sets", nargs="*", default=["full", "noq"], choices=list(SETS))
    ap.add_argument("--labels", default="/content/stageA_labels", help="fit: where to write per-point labels")
    ap.add_argument("--sizes", type=int, nargs="*", default=[5, 10, 20, 40])
    ap.add_argument("--size-iter", type=int, default=20, help="sizeup: fixed number of k-means iterations")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--memory", default="8g")
    a = ap.parse_args()
    if a.mode in ("fit", "sizeup") and not a.k:
        raise SystemExit("--k is required for fit and sizeup (choose it from the sweep)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spark = start(a.workers, a.memory)
    f = load(spark, a.features, a.exclude)
    print(f"Spark {spark.version}, local[{a.workers}], driver memory {a.memory}; mode {a.mode}; "
          f"excluded: {a.exclude or 'none'}")
    t0 = time.perf_counter()
    {"sweep": mode_sweep, "fit": mode_fit, "sizeup": mode_sizeup}[a.mode](spark, f, out, a)
    log = out / "stageA_runs.csv"
    row = pd.DataFrame([{"timestamp": datetime.now().isoformat(timespec="seconds"), "mode": a.mode, "k": a.k,
                         "sets": " ".join(a.sets), "total_s": round(time.perf_counter() - t0, 1)}])
    (pd.concat([pd.read_csv(log), row]) if log.exists() else row).to_csv(log, index=False)
    spark.stop()
    print(f"  done in {time.perf_counter() - t0:.0f} s; outputs in {out}")


if __name__ == "__main__":
    main()
