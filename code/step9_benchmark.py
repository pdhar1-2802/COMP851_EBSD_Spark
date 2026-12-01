#!/usr/bin/env python3
# =============================================================================
#  step9_benchmark.py  --  COMP 851: wall time, benchmarking, comparative analysis
#
#  The same k-means problem (Stage A: 5 features, k = 4, fixed number of
#  iterations) solved by two tools on the same Colab machine:
#    Spark MLlib KMeans    (distributed engine, here in local mode)
#    scikit-learn KMeans   (single-node library, data in memory as NumPy)
#  at increasing data sizes (5, 10, 20, 40 maps) and with 1 and 2 threads.
#
#  Reported for every (tool, threads, size):
#    load_s        reading the data and getting it ready (Spark: read, transform,
#                  cache; scikit-learn: read into NumPy) -- the "overhead" part
#    fit_s         k-means only, data already in memory -- the "no-overhead" part
#    s_per_iter    fit_s / iterations (k-means may stop early; this is comparable)
#    total_s       load_s + fit_s
#  and, at each size: do both tools find the same states? Both are run to
#  convergence on the same sample of points and their labels compared (adjusted
#  Rand index), and their fit cost per point is reported.
#  Note: the first Spark load in each session includes JVM start-up.
#
#  Derived (Week 7 definitions, cores fixed or varied on ONE physical core):
#    sizeup      time per iteration at m x data / at data, per tool and threads
#    "speedup"   time with 1 thread / time with 2 threads. Colab has 1 physical
#                core with 2 hyperthreads, so this is NOT a multi-core speedup;
#                it is reported as such.
#
#  USAGE
#    python step9_benchmark.py --features /content/features --out {BASE}/bench_out \
#        --exclude 4-2_10_400 [--predictor {BASE}/predictor.json]
# =============================================================================
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

FEATS = ["kam_deg", "log_grod", "log_gos", "log_ecd", "d_gb_norm"]
EPS = 0.1


def map_order(features, exclude):
    import pyarrow.dataset as pds
    ds = pds.dataset(features, format="parquet", partitioning="hive")
    maps = sorted(set(ds.to_table(columns=["scan_id"]).column("scan_id").to_pylist()) - set(exclude))
    return list(np.random.default_rng(5).permutation(maps))           # same order as step6 sizeup


def load_numpy(features, maps):
    import pyarrow.dataset as pds
    ds = pds.dataset(features, format="parquet", partitioning="hive")
    t = ds.to_table(columns=["kam_deg", "grod_deg", "gos_deg", "log_ecd", "d_gb_norm"],
                    filter=pds.field("scan_id").isin(maps))
    d = {c: t.column(c).to_numpy() for c in t.column_names}
    return np.c_[d["kam_deg"], np.log(d["grod_deg"] + EPS), np.log(d["gos_deg"] + EPS), d["log_ecd"], d["d_gb_norm"]]


def spark_session(threads):
    from pyspark.sql import SparkSession
    s = (SparkSession.builder.master(f"local[{threads}]").appName(f"bench-{threads}")
         .config("spark.driver.memory", "8g").config("spark.sql.shuffle.partitions", "16")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    s.sparkContext.setLogLevel("ERROR")
    return s


def spark_load(spark, features, maps, mean, sd):
    from pyspark import StorageLevel
    from pyspark.ml.feature import VectorAssembler
    from pyspark.sql import functions as F
    f = spark.read.parquet(features).where(F.col("scan_id").isin(maps))
    raw = {"kam_deg": F.col("kam_deg"), "log_grod": F.log(F.col("grod_deg") + EPS),
           "log_gos": F.log(F.col("gos_deg") + EPS), "log_ecd": F.col("log_ecd"), "d_gb_norm": F.col("d_gb_norm")}
    f = f.select(*[((raw[c] - float(mean[i])) / float(sd[i])).alias(c) for i, c in enumerate(FEATS)])
    data = VectorAssembler(inputCols=FEATS, outputCol="features").transform(f).select("features")
    data = data.persist(StorageLevel.MEMORY_AND_DISK)
    n = data.count()
    return data, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--predictor", default=None, help="predictor.json: reuse its scaling (else computed here)")
    ap.add_argument("--sizes", type=int, nargs="*", default=[5, 10, 20, 40])
    ap.add_argument("--threads", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--iters", type=int, default=5, help="fixed k-means iterations per fit")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--sample", type=int, default=100_000, help="points used for the agreement check")
    ap.add_argument("--tools", nargs="*", default=["sklearn", "spark"], choices=["sklearn", "spark"])
    a = ap.parse_args()

    from sklearn.cluster import KMeans as SKMeans
    from sklearn.metrics import adjusted_rand_score
    from threadpoolctl import threadpool_limits

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    order = map_order(a.features, a.exclude)
    sizes = [s for s in a.sizes if s <= len(order)]

    # one scaling for every tool and size (the Stage A scaling)
    if a.predictor and Path(a.predictor).exists():
        pj = json.loads(Path(a.predictor).read_text())
        mean, sd = np.array(pj["scaler_mean"]), np.array(pj["scaler_sd"])
        print("  scaling taken from predictor.json")
    else:
        X = load_numpy(a.features, order)
        mean, sd = X.mean(axis=0), X.std(axis=0, ddof=1)
        del X
        print("  scaling computed from all training maps")

    rows, samples = [], {}
    # ---------------- scikit-learn (single node) ----------------
    if "sklearn" in a.tools:
        for m in sizes:
            t0 = time.perf_counter()
            X = (load_numpy(a.features, order[:m]) - mean) / sd
            load_s = time.perf_counter() - t0
            rng = np.random.default_rng(1)
            samples[m] = X[rng.choice(len(X), size=min(a.sample, len(X)), replace=False)]
            for th in a.threads:
                walls, its = [], []
                for r in range(a.repeats):
                    km = SKMeans(n_clusters=a.k, init="k-means++", n_init=1, max_iter=a.iters, tol=0.0,
                                 algorithm="lloyd", random_state=100 + r)
                    with threadpool_limits(limits=th):
                        t = time.perf_counter()
                        km.fit(X)
                        walls.append(time.perf_counter() - t)
                    its.append(km.n_iter_)
                fit_s, it = statistics.median(walls), statistics.median(its)
                rows.append({"tool": "scikit-learn", "threads": th, "maps": m, "points": len(X), "load_s": load_s,
                             "fit_s": fit_s, "iterations": it, "s_per_iter": fit_s / it, "total_s": load_s + fit_s,
                             "cost_per_point": km.inertia_ / len(X)})
                print(f"  scikit-learn  {th} thread(s)  {m:>2} maps  {len(X):>11,} pts  load {load_s:6.1f} s  "
                      f"fit {fit_s:6.2f} s  ({it} it, {fit_s / it:.3f} s/it)", flush=True)
            del X
        pd.DataFrame(rows).to_csv(out / "bench_results.csv", index=False)

    # ---------------- Spark MLlib (local mode) ----------------
    if "spark" in a.tools:
        from pyspark.ml.clustering import KMeans
        from pyspark.ml.feature import VectorAssembler
        for th in a.threads:
            spark = spark_session(th)
            warmed = False
            for m in sizes:
                t0 = time.perf_counter()
                data, n = spark_load(spark, a.features, order[:m], mean, sd)
                load_s = time.perf_counter() - t0
                if not warmed:                                   # JVM warm-up, discarded
                    KMeans(k=a.k, seed=99, maxIter=2).fit(data)
                    warmed = True
                walls, its = [], []
                for r in range(a.repeats):
                    km = KMeans(k=a.k, seed=100 + r, maxIter=a.iters, tol=0.0)
                    t = time.perf_counter()
                    model = km.fit(data)
                    walls.append(time.perf_counter() - t)
                    its.append(model.summary.numIter)
                fit_s, it = statistics.median(walls), statistics.median(its)
                row = {"tool": "Spark MLlib", "threads": th, "maps": m, "points": n, "load_s": load_s,
                       "fit_s": fit_s, "iterations": it, "s_per_iter": fit_s / it, "total_s": load_s + fit_s,
                       "cost_per_point": model.summary.trainingCost / n}
                # do both tools find the same states? Timed fits stop after a fixed number of
                # iterations (not converged), so agreement is checked separately: both tools are
                # run to convergence on the same sample of points and their labels compared.
                if m in samples and th == a.threads[0]:
                    smp = spark.createDataFrame(pd.DataFrame(samples[m], columns=FEATS))
                    smp = VectorAssembler(inputCols=FEATS, outputCol="features").transform(smp).cache()
                    sp_conv = KMeans(k=a.k, seed=1, maxIter=100).fit(smp)
                    sp_lab = np.array([r_[0] for r_ in sp_conv.transform(smp).select("prediction").collect()])
                    sk_conv = SKMeans(n_clusters=a.k, n_init=3, max_iter=100, random_state=1).fit(samples[m])
                    row["ari_vs_sklearn"] = adjusted_rand_score(sp_lab, sk_conv.labels_)
                    smp.unpersist()
                rows.append(row)
                print(f"  Spark MLlib   {th} thread(s)  {m:>2} maps  {n:>11,} pts  load {load_s:6.1f} s  "
                      f"fit {fit_s:6.2f} s  ({it} it, {fit_s / it:.3f} s/it)"
                      + (f"  converged agreement with scikit-learn ARI {row['ari_vs_sklearn']:.3f}"
                         if "ari_vs_sklearn" in row else ""),
                      flush=True)
                data.unpersist()
                pd.DataFrame(rows).to_csv(out / "bench_results.csv", index=False)
            spark.stop()

    # ---------------- derived: sizeup, thread "speedup", Spark vs scikit-learn -------------
    t = pd.DataFrame(rows)
    base = t.groupby(["tool", "threads"]).apply(lambda g: g.sort_values("maps").iloc[0], include_groups=False)
    t = t.merge(base[["points", "s_per_iter"]].rename(columns={"points": "p0", "s_per_iter": "spi0"}),
                left_on=["tool", "threads"], right_index=True)
    t["data_ratio"] = t.points / t.p0
    t["sizeup"] = t.s_per_iter / t.spi0
    t["sizeup_per_data"] = t.sizeup / t.data_ratio
    if set(a.threads) >= {1, 2}:
        one = t[t.threads == 1].set_index(["tool", "maps"]).s_per_iter
        two = t[t.threads == 2].set_index(["tool", "maps"]).s_per_iter
        t["thread_speedup_1to2"] = [one.get((r_.tool, r_.maps), np.nan) / two.get((r_.tool, r_.maps), np.nan)
                                    if r_.threads == 2 else np.nan for r_ in t.itertuples()]
    t = t.drop(columns=["p0", "spi0"]).sort_values(["tool", "threads", "maps"])
    t.to_csv(out / "bench_results.csv", index=False)
    print("\n  summary (fit = no-overhead; total = load + fit; sizeup per iteration, same threads):")
    cols = ["tool", "threads", "maps", "points", "load_s", "fit_s", "s_per_iter", "sizeup", "sizeup_per_data"] + \
           [c for c in ("thread_speedup_1to2", "ari_vs_sklearn") if c in t]
    print("    " + t[cols].round(3).to_string(index=False).replace("\n", "\n    "))
    if {"Spark MLlib", "scikit-learn"} <= set(t.tool):
        cmp_ = t.pivot_table(index=["threads", "maps"], columns="tool", values="s_per_iter")
        cmp_["spark_over_sklearn"] = cmp_["Spark MLlib"] / cmp_["scikit-learn"]
        print("\n  time per iteration, Spark / scikit-learn (> 1: Spark slower on this machine):")
        print("    " + cmp_.round(3).to_string().replace("\n", "\n    "))
    figure(t, out)
    print(f"\n  outputs: {out / 'bench_results.csv'}, {out / 'fig14_benchmark.png'}")


def figure(t, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 200, "savefig.bbox": "tight"})
    style = {("Spark MLlib", 1): ("#8FA3C5", "o--"), ("Spark MLlib", 2): ("#1F3864", "o-"),
             ("scikit-learn", 1): ("#E8A87C", "s--"), ("scikit-learn", 2): ("#C55A11", "s-")}
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for (tool, th), g in t.groupby(["tool", "threads"]):
        g = g.sort_values("points")
        c, ls = style.get((tool, th), ("grey", "o-"))
        ax[0].loglog(g.points, g.s_per_iter, ls, color=c, ms=4, label=f"{tool}, {th} thread{'s' if th > 1 else ''}")
        ax[1].plot(g.data_ratio, g.sizeup, ls, color=c, ms=4)
    lim = t.data_ratio.max()
    ax[1].plot([1, lim], [1, lim], color="grey", lw=0.8, ls=":", label="linear (ideal)")
    ax[0].set_xlabel("points"); ax[0].set_ylabel("seconds per k-means iteration")
    ax[0].set_title("Wall time per iteration", fontsize=8)
    ax[1].set_xlabel("data ratio (vs smallest size)"); ax[1].set_ylabel("sizeup")
    ax[1].set_title("Sizeup (cores fixed)", fontsize=8); ax[1].legend(fontsize=6.5, frameon=False)
    ax[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig14_benchmark.png"); plt.close(fig)


if __name__ == "__main__":
    main()
