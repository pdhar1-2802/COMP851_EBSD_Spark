#!/usr/bin/env python3
# =============================================================================
#  step11_scalability.py  --  COMP 851: the three scalability measurements
#  (Week 7 definitions) for Stage A k-means (Spark MLlib), on ONE multi-core machine
#
#    SPEEDUP  same data, more cores:          S(n) = T(1 core, D) / T(n cores, D)      ideal n
#    SCALEUP  data and cores grow together:   U(n) = T(1 core, D) / T(n cores, n x D)  ideal 1
#    SIZEUP   same cores, more data:          Z(m) = T(c cores, m x D) / T(c cores, D) ideal <= m
#
#  Unit of data = whole maps (5, 10, 20, 40 maps ~ 2.1, 4.2, 8.2, 17.5 M points).
#  Unit of time = seconds per k-means iteration, fit only (data already loaded and
#  cached = "no-overhead"); load time is recorded separately ("overhead").
#  Every configuration: one discarded warm-up fit, then --repeats timed fits.
#
#  Partitions: the cached data is repartitioned to a FIXED number of partitions
#  (default 48 = 4 x 12 cores) for every run, so no core sits idle because a small
#  data set has too few partitions, and partitioning is the same across core counts.
#
#  Records the machine (CPU, cores, memory, OS) in scal_system.txt.
#
#  USAGE (laptop, WSL2 Ubuntu)
#    python step11_scalability.py --features ~/features --out ~/scal_out \
#        --exclude 4-2_10_400 --predictor ~/predictor.json
#    Windows (no WSL): runs natively; data are loaded with pyarrow (--load arrow, the default
#    on Windows) because Spark's own file reader needs Hadoop helper files there.
#    options: --cores 1 2 4 8 12  --speedup-maps 10  --scaleup 1:5 2:10 4:20 8:40
#             --sizeup-cores 4  --sizes 5 10 20 40  --iters 10 --repeats 3
# =============================================================================
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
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
    return list(np.random.default_rng(5).permutation(maps))          # same order as step6 / step9


def scaling(features, maps, predictor):
    if predictor and Path(predictor).exists():
        pj = json.loads(Path(predictor).read_text())
        return np.array(pj["scaler_mean"]), np.array(pj["scaler_sd"])
    import pyarrow.dataset as pds
    t = pds.dataset(features, format="parquet", partitioning="hive").to_table(
        columns=["kam_deg", "grod_deg", "gos_deg", "log_ecd", "d_gb_norm"], filter=pds.field("scan_id").isin(maps))
    d = {c: t.column(c).to_numpy() for c in t.column_names}
    X = np.c_[d["kam_deg"], np.log(d["grod_deg"] + EPS), np.log(d["gos_deg"] + EPS), d["log_ecd"], d["d_gb_norm"]]
    return X.mean(axis=0), X.std(axis=0, ddof=1)


def system_info(out):
    lines = [f"platform: {platform.platform()}", f"python: {platform.python_version()}",
             f"os.cpu_count (logical): {os.cpu_count()}"]
    cmds = ([["powershell", "-NoProfile", "-Command",
              "Get-CimInstance Win32_Processor | Format-List Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed;"
              "Get-CimInstance Win32_ComputerSystem | Format-List TotalPhysicalMemory"]]
            if os.name == "nt" else [["lscpu"], ["free", "-g"]])
    for cmd in cmds:
        try:
            lines.append(subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout)
        except Exception:
            pass
    (out / "scal_system.txt").write_text("\n".join(lines))
    model = next((ln.split(":", 1)[1].strip() for ln in "\n".join(lines).splitlines()
                  if ln.strip().startswith(("Model name", "Name"))), platform.processor() or "?")
    print(f"  machine: {model}; logical CPUs {os.cpu_count()}; details in scal_system.txt")


class Runner:
    """One Spark session per core count; data sets cached per map count."""

    def __init__(self, a, order, mean, sd):
        self.a, self.order, self.mean, self.sd = a, order, mean, sd
        self.spark, self.cores, self.cache = None, None, {}

    def session(self, cores):
        if self.cores == cores:
            return
        if self.spark is not None:
            for d in self.cache.values():
                d[0].unpersist()
            self.cache = {}
            self.spark.stop()
        from pyspark.sql import SparkSession
        self.spark = (SparkSession.builder.master(f"local[{cores}]").appName(f"scal-{cores}")
                      .config("spark.driver.memory", self.a.memory)
                      .config("spark.sql.shuffle.partitions", str(self.a.partitions))
                      .config("spark.ui.showConsoleProgress", "false")
                      .config("spark.sql.execution.arrow.pyspark.enabled", "true")
                      .config("spark.default.parallelism", str(self.a.partitions))
                      .config("spark.driver.maxResultSize", "2g").getOrCreate())
        self.spark.sparkContext.setLogLevel("ERROR")
        self.cores, self.warmed = cores, False

    def data(self, maps):
        if maps in self.cache:
            return self.cache[maps]
        from pyspark import StorageLevel
        from pyspark.ml.feature import VectorAssembler
        from pyspark.sql import functions as F
        t = time.perf_counter()
        if self.a.load == "arrow":
            # Windows without Hadoop helpers (winutils.exe / hadoop.dll): pyarrow reads the
            # Parquet files, Spark receives the table in memory via Arrow. Only loading
            # differs; the timed k-means fit runs in Spark exactly as before.
            import pyarrow.dataset as pds
            tab = pds.dataset(self.a.features, format="parquet", partitioning="hive").to_table(
                columns=["kam_deg", "grod_deg", "gos_deg", "log_ecd", "d_gb_norm"],
                filter=pds.field("scan_id").isin(self.order[:maps]))
            c = {k: tab.column(k).to_numpy() for k in tab.column_names}
            X = np.c_[c["kam_deg"], np.log(c["grod_deg"] + EPS), np.log(c["gos_deg"] + EPS), c["log_ecd"], c["d_gb_norm"]]
            X = (X - self.mean) / self.sd
            # with spark.default.parallelism = partitions, Arrow slices the table into that many
            # partitions directly -- no repartition shuffle through temporary files (slow on Windows)
            f = self.spark.createDataFrame(pd.DataFrame(X, columns=FEATS))
            del X, c, tab
        else:
            f = self.spark.read.parquet(self.a.features).where(F.col("scan_id").isin(self.order[:maps]))
            raw = {"kam_deg": F.col("kam_deg"), "log_grod": F.log(F.col("grod_deg") + EPS),
                   "log_gos": F.log(F.col("gos_deg") + EPS), "log_ecd": F.col("log_ecd"), "d_gb_norm": F.col("d_gb_norm")}
            f = f.select(*[((raw[c] - float(self.mean[i])) / float(self.sd[i])).alias(c) for i, c in enumerate(FEATS)])
        d = VectorAssembler(inputCols=FEATS, outputCol="features").transform(f).select("features")
        if self.a.load == "arrow":
            # Arrow hands over one partition per 10,000-row batch (213 for 5 maps); merge them
            # into the fixed count WITHOUT a shuffle (coalesce is a narrow operation)
            d = d.coalesce(self.a.partitions)
        else:
            d = d.repartition(self.a.partitions)
        d = d.persist(StorageLevel.MEMORY_AND_DISK)
        n = d.count()
        self.parts = d.rdd.getNumPartitions()
        self.cache[maps] = (d, n, time.perf_counter() - t)
        return self.cache[maps]

    def time_fit(self, cores, maps):
        from pyspark.ml.clustering import KMeans
        self.session(cores)
        d, n, load_s = self.data(maps)
        if not self.warmed:                                   # JVM warm-up, discarded
            KMeans(k=self.a.k, seed=99, maxIter=2).fit(d)
            self.warmed = True
        per_it, walls = [], []
        for r in range(self.a.repeats):
            km = KMeans(k=self.a.k, seed=100 + r, maxIter=self.a.iters, tol=0.0)
            t = time.perf_counter()
            m = km.fit(d)
            w = time.perf_counter() - t
            walls.append(w)
            per_it.append(w / max(1, m.summary.numIter))
        return {"cores": cores, "maps": maps, "points": n, "load_s": round(load_s, 2),
                "fit_s_median": round(statistics.median(walls), 3), "s_per_iter": statistics.median(per_it),
                "s_per_iter_min": min(per_it), "s_per_iter_max": max(per_it), "repeats": self.a.repeats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--predictor", default=None)
    ap.add_argument("--cores", type=int, nargs="*", default=[1, 2, 4, 8, 12])
    ap.add_argument("--speedup-maps", type=int, default=10)
    ap.add_argument("--scaleup", nargs="*", default=["1:5", "2:10", "4:20", "8:40"], help="cores:maps pairs")
    ap.add_argument("--sizeup-cores", type=int, default=4)
    ap.add_argument("--sizes", type=int, nargs="*", default=[5, 10, 20, 40])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--partitions", type=int, default=48)
    ap.add_argument("--memory", default="6g")
    ap.add_argument("--measure", nargs="*", default=["speedup", "scaleup", "sizeup"])
    ap.add_argument("--load", choices=["spark", "arrow"], default="arrow" if os.name == "nt" else "spark",
                    help="how data reach Spark: spark (spark.read.parquet) or arrow (pyarrow -> in-memory; "
                         "default on Windows, where Spark's file reader needs Hadoop helpers)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    system_info(out)
    order = map_order(a.features, a.exclude)
    mean, sd = scaling(a.features, order, a.predictor)
    R = Runner(a, order, mean, sd)
    rows = []
    log = out / "scal_results.csv"

    def run(kind, cores, maps):
        r = R.time_fit(cores, maps)
        r["measurement"] = kind
        rows.append(r)
        pd.DataFrame(rows).to_csv(log, index=False)
        print(f"  {kind:<8} {cores:>2} cores  {maps:>2} maps  {r['points']:>11,} pts  {R.parts} partitions  "
              f"load {r['load_s']:6.1f} s  "
              f"{r['s_per_iter']:.3f} s/iteration (min {r['s_per_iter_min']:.3f}, max {r['s_per_iter_max']:.3f})",
              flush=True)

    # group runs by core count so each Spark session is started once
    plan = []
    if "speedup" in a.measure:
        plan += [("speedup", c, a.speedup_maps) for c in a.cores]
    if "scaleup" in a.measure:
        plan += [("scaleup", int(p.split(":")[0]), int(p.split(":")[1])) for p in a.scaleup]
    if "sizeup" in a.measure:
        plan += [("sizeup", a.sizeup_cores, m) for m in a.sizes]
    plan = [p for p in plan if p[2] <= len(order) and p[1] <= (os.cpu_count() or 1)]
    for kind, c, m in sorted(plan, key=lambda p: (p[1], p[2])):
        run(kind, c, m)
    if R.spark is not None:
        R.spark.stop()

    t = pd.DataFrame(rows)
    res = []
    sp = t[t.measurement == "speedup"].sort_values("cores")
    if len(sp):
        base = sp.s_per_iter.iloc[0]
        for r in sp.itertuples():
            res.append({"measurement": "speedup", "cores": r.cores, "maps": r.maps, "value": base / r.s_per_iter,
                        "ideal": r.cores, "efficiency": base / r.s_per_iter / r.cores})
    su = t[t.measurement == "scaleup"].sort_values("cores")
    if len(su):
        base = su.s_per_iter.iloc[0]
        for r in su.itertuples():
            res.append({"measurement": "scaleup", "cores": r.cores, "maps": r.maps, "value": base / r.s_per_iter,
                        "ideal": 1.0, "efficiency": base / r.s_per_iter})
    sz = t[t.measurement == "sizeup"].sort_values("maps")
    if len(sz):
        b = sz.iloc[0]
        for r in sz.itertuples():
            ratio = r.points / b.points
            res.append({"measurement": "sizeup", "cores": r.cores, "maps": r.maps, "value": r.s_per_iter / b.s_per_iter,
                        "ideal": ratio, "efficiency": ratio / (r.s_per_iter / b.s_per_iter)})
    res = pd.DataFrame(res)
    res.to_csv(out / "scal_summary.csv", index=False)
    print("\n  summary (time = seconds per k-means iteration, fit only):")
    print("    " + res.round(3).to_string(index=False).replace("\n", "\n    "))
    print("  speedup ideal = cores; scaleup ideal = 1; sizeup ideal <= data ratio (efficiency >= 1 is ideal or better)")
    figure(res, out)
    print(f"  outputs in {out}: scal_results.csv, scal_summary.csv, scal_system.txt, fig16_scalability.png")


def figure(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 200, "savefig.bbox": "tight"})
    fig, ax = plt.subplots(1, 3, figsize=(9.0, 2.9))
    for i, (kind, xcol, xl, title) in enumerate((("speedup", "cores", "cores", "Speedup (same data)"),
                                                  ("scaleup", "cores", "cores (data grows with cores)", "Scaleup"),
                                                  ("sizeup", "maps", "maps (cores fixed)", "Sizeup"))):
        g = res[res.measurement == kind]
        if not len(g):
            ax[i].set_visible(False)
            continue
        ax[i].plot(g[xcol], g.value, "o-", color="#1F3864", label="measured")
        ax[i].plot(g[xcol], g.ideal, ":", color="grey", label="ideal")
        ax[i].set_xlabel(xl); ax[i].set_title(title, fontsize=8)
        ax[i].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig16_scalability.png"); plt.close(fig)


if __name__ == "__main__":
    main()
