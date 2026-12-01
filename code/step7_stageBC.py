#!/usr/bin/env python3
# =============================================================================
#  step7_stageBC.py  --  COMP 851, Stage B (state fractions) + Stage C (properties)
#
#  STAGE B  (Spark)  turn 17.5 M labelled points into one small "fingerprint" per
#     map: the fraction of its points in each deformation state, plus the spread
#     of those fractions over the map's 12 tiles (an error bar), plus the map means
#     of KAM and GROD (the conventional averages) from the same points.
#       groupBy().pivot()  -> state counts per map (MapReduce with combiner)
#       broadcast join     -> processing conditions and properties (conditions.csv)
#
#  STAGE C  (single node: 39 rows)  do the fingerprints explain the properties
#     better than what we already know? Leave-one-condition-out (LOO) prediction
#     of YS, UTS, uniform elongation, elongation at break, hardness, comparing
#       B1  process only            : strain (eps_PS) + temperature + schedule (3-3 / 4-2)
#       B2  process + averages      : B1 + map mean KAM + map mean GROD (= GOS)
#       S   process + states        : B1 + state fractions (3 free; they sum to 1)
#       SU  process + states + unindexed fraction (D22)
#       BS  process + averages + states: the decisive test -- do the states add
#           information BEYOND the averages? (permutation keeps process + averages fixed)
#     All models are ordinary least squares. The question is whether S beats B1
#     and B2 out of sample. A permutation test (fractions shuffled between maps,
#     process kept) gives the chance level of the gain, so a lucky improvement on
#     39 specimens is not mistaken for a real one.
#
#  STAGE C, Spark ML version (course Weeks 8 and 11), run in addition:
#     the same four models as Spark ML Pipelines
#       StringIndexer -> OneHotEncoder (schedule 3-3 / 4-2, a categorical variable)
#       VectorAssembler -> StandardScaler -> VectorAssembler(+ schedule) -> LinearRegression
#     inside NESTED cross-validation: 10 outer folds (each condition predicted once,
#     by a model that never saw it) x 3 inner folds (CrossValidator + ParamGridBuilder
#     choose the regularisation strength), scored with RegressionEvaluator.
#     The same outer folds are used for every model, so the comparison is paired.
#     With 39 specimens this is not a big-data computation; it is here because it is
#     the correct way to tune and test a model, and the least-squares LOO above
#     (with its permutation test) remains the primary statistical result.
#
#  USAGE  (1) Stage B + least-squares Stage C (minutes); (2) Spark ML nested CV (longer)
#    python step7_stageBC.py --labels {BASE}/stageA_labels/noq_k4 --features /content/features \
#        --conditions {BASE}/conditions.csv --validation {STORE}/validation_table.csv \
#        --out {BASE}/stageBC_out --exclude 4-2_10_400
#    python step7_stageBC.py --out {BASE}/stageBC_out --spark-ml
#    python step7_stageBC.py --out {BASE}/stageBC_out --c-only      (least-squares Stage C again, no Spark)
# =============================================================================
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROPS = [("ys_mpa", "ys_sd", "YS (MPa)"), ("uts_mpa", "uts_sd", "UTS (MPa)"),
         ("uniform_e_pct", "uniform_e_sd", "Uniform elong. (%)"), ("e_break_pct", "e_break_sd", "Elong. at break (%)"),
         ("hardness", "hardness_sd", "Hardness")]


# ---------------------------------------------------------------------------
def stage_b(a, out):
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    spark = (SparkSession.builder.master(f"local[{a.workers}]").appName("stageB")
             .config("spark.driver.memory", "6g").config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    lab = spark.read.parquet(a.labels)
    feat = spark.read.parquet(a.features)
    if a.exclude:
        lab = lab.where(~F.col("scan_id").isin(a.exclude))
        feat = feat.where(~F.col("scan_id").isin(a.exclude))
    k = lab.agg(F.max("state")).collect()[0][0] + 1
    states = list(range(k))
    cond = spark.createDataFrame(pd.read_csv(a.conditions))

    # per-map state counts: groupBy + pivot (each partition counts its rows per
    # (map, state); partial counts are combined) -> one row per map
    counts = lab.groupBy("scan_id").pivot("state", states).count().fillna(0)
    means = feat.groupBy("scan_id").agg(F.count(F.lit(1)).alias("n_feat"), F.avg("kam_deg").alias("mean_kam"),
                                         F.avg("grod_deg").alias("mean_grod"))
    m = (counts.join(means, "scan_id").join(F.broadcast(cond), "scan_id").toPandas())
    tot = m[[str(s) for s in states]].sum(axis=1)
    assert (tot == m.n_feat).all(), "labels and features disagree on the number of points per map"
    for s in states:
        m[f"f{s}"] = m[str(s)] / tot
    # per-tile fractions -> spread over tiles (error bar for each map's fingerprint)
    t = (lab.groupBy("scan_id", "tile_id").pivot("state", states).count().fillna(0).toPandas())
    tt = t[[str(s) for s in states]].sum(axis=1)
    for s in states:
        t[f"f{s}"] = t[str(s)] / tt
    sd = t.groupby("scan_id")[[f"f{s}" for s in states]].std().add_suffix("_tile_sd").reset_index()
    m = m.merge(sd, on="scan_id", how="left")
    if a.validation and Path(a.validation).exists():
        v = pd.read_csv(a.validation)[["scan_id", "pct_unindexed_raw"]]
        m = m.merge(v, on="scan_id", how="left")
    m = m.drop(columns=[str(s) for s in states]).sort_values("scan_id").reset_index(drop=True)
    m.to_csv(out / "stageB_map_fingerprints.csv", index=False)
    t.to_csv(out / "stageB_tile_fractions.csv", index=False)
    spark.stop()
    print(f"  Stage B: {len(m)} maps, {int(tot.sum()):,} points, {k} states; tile spread of fractions "
          f"median {np.nanmedian(m[[f'f{s}_tile_sd' for s in states]].values):.3f}")
    show = m[["scan_id", "eps_ps", "temp_C"] + [f"f{s}" for s in states]].copy()
    print("    " + show.sort_values(["temp_C", "eps_ps"]).round(3).to_string(index=False).replace("\n", "\n    "))
    return m, states


# ---------------------------------------------------------------------------
def loo_r2(X, y):
    """Leave-one-out R^2 and RMSE of ordinary least squares with an intercept."""
    n = len(y)
    X1 = np.c_[np.ones(n), X]
    pred = np.empty(n)
    for i in range(n):
        tr = np.arange(n) != i
        beta, *_ = np.linalg.lstsq(X1[tr], y[tr], rcond=None)
        pred[i] = X1[i] @ beta
    ss = ((y - pred) ** 2).sum()
    return 1 - ss / ((y - y.mean()) ** 2).sum(), float(np.sqrt(ss / n))


def stage_c(m, states, out, n_perm, seed=0):
    r = m[(m.scan_id != "AR") & m.temp_C.notna()].reset_index(drop=True)
    free = [f"f{s}" for s in states[1:]]              # fractions sum to 1: drop one to avoid collinearity
    r["is_42"] = r.scan_id.str.startswith("4-2").astype(float)     # schedule 4:2 vs 3:3
    proc = r[["eps_ps", "temp_C", "is_42"]].values
    blocks = {
        "B1 process": proc,
        "B2 process + averages": np.c_[proc, r[["mean_kam", "mean_grod"]].values],
        "S  process + states": np.c_[proc, r[free].values],
    }
    if "pct_unindexed_raw" in r:
        blocks["SU process + states + unindexed"] = np.c_[proc, r[free].values, r[["pct_unindexed_raw"]].values]
    avg = r[["mean_kam", "mean_grod"]].values
    blocks["BS process + averages + states"] = np.c_[proc, avg, r[free].values]
    rng = np.random.default_rng(seed)
    rows, micro = [], []
    print(f"  Stage C: {len(r)} rolled conditions, leave-one-condition-out, ordinary least squares")
    for col, sdcol, label in PROPS:
        y = r[col].values.astype(float)
        ceiling = 1 - (r[sdcol] ** 2).mean() / r[col].var()
        res = {name: loo_r2(X, y) for name, X in blocks.items()}
        # permutation test for S: shuffle the state fractions between maps, keep the process columns
        obs = res["S  process + states"][0]
        perm = np.array([loo_r2(np.c_[proc, r[free].values[rng.permutation(len(r))]], y)[0]
                         for _ in range(n_perm)])
        p = (1 + (perm >= obs).sum()) / (1 + n_perm)
        # do the states add anything BEYOND the averages? shuffle only the fractions,
        # keep process and averages in place
        obs_bs = res["BS process + averages + states"][0]
        perm_bs = np.array([loo_r2(np.c_[proc, avg, r[free].values[rng.permutation(len(r))]], y)[0]
                            for _ in range(n_perm)])
        p_bs = (1 + (perm_bs >= obs_bs).sum()) / (1 + n_perm)
        # MICROSTRUCTURE ONLY (processing unknown): states alone vs averages alone.
        # Permutation: shuffle the microstructure between maps (= no link to the property).
        ms, ma = loo_r2(r[free].values, y), loo_r2(avg, y)
        p_ms = (1 + sum(loo_r2(r[free].values[rng.permutation(len(r))], y)[0] >= ms[0]
                        for _ in range(n_perm))) / (1 + n_perm)
        p_ma = (1 + sum(loo_r2(avg[rng.permutation(len(r))], y)[0] >= ma[0]
                        for _ in range(n_perm))) / (1 + n_perm)
        for name, (r2_, rmse_), pp in (("MS states only", ms, p_ms), ("MA averages only", ma, p_ma)):
            rows.append({"property": label, "model": name, "loo_r2": r2_, "loo_rmse": rmse_,
                         "gain_vs_B1": np.nan, "gain_vs_B2": np.nan, "noise_ceiling": ceiling,
                         "perm_p_micro_only": pp})
        micro.append(f"    {label:<20} states only {ms[0]:.3f} (p = {p_ms:.3f})   averages only {ma[0]:.3f} "
                     f"(p = {p_ma:.3f})")
        for name, (r2, rmse) in res.items():
            rows.append({"property": label, "model": name, "loo_r2": r2, "loo_rmse": rmse,
                         "gain_vs_B1": r2 - res["B1 process"][0], "noise_ceiling": ceiling,
                         "gain_vs_B2": r2 - res["B2 process + averages"][0],
                         "perm_p_S": p if name.startswith("S ") else np.nan,
                         "perm_p_beyond_averages": p_bs if name.startswith("BS") else np.nan,
                         "perm_r2_95pct": np.quantile(perm, 0.95) if name.startswith("S ") else np.nan})
        print(f"    {label:<20} " + "   ".join(f"{n.split()[0]} {v[0]:.3f}" for n, v in res.items())
              + f"   | ceiling ~{ceiling:.2f} | S vs shuffled p = {p:.3f} | states beyond averages p = {p_bs:.3f}")
    print("  Microstructure ONLY (no processing inputs), leave-one-out R2, permutation p:")
    print("\n".join(micro))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "stageC_results.csv", index=False)
    print("  Reading: S beats B1 only if its LOO R2 is higher AND p is small (the gain is unlikely with")
    print("  shuffled fingerprints). BS vs B2 with 'states beyond averages p' is the decisive test:")
    print("  do the state fractions add information that the map averages do not already carry?")
    return tab, r


def stage_c_spark(m, states, out, a):
    """Spark ML Pipelines in 10 x 3 nested cross-validation (Weeks 8 and 11)."""
    from pyspark.ml import Pipeline
    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
    from pyspark.ml.regression import LinearRegression
    from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    spark = (SparkSession.builder.master(f"local[{a.workers}]").appName("stageC-ml")
             .config("spark.driver.memory", "4g").config("spark.sql.shuffle.partitions", "4")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    r = m[(m.scan_id != "AR") & m.temp_C.notna()].reset_index(drop=True).copy()
    r["schedule"] = r.scan_id.str[:3]
    rng = np.random.default_rng(124)
    r["outer_fold"] = rng.permutation(np.arange(len(r)) % a.outer)       # same folds for every model
    free = [f"f{s}" for s in states[1:]]
    blocks = {"B1 process": ["eps_ps", "temp_C"],
              "B2 process + averages": ["eps_ps", "temp_C", "mean_kam", "mean_grod"],
              "S  process + states": ["eps_ps", "temp_C"] + free}
    if "pct_unindexed_raw" in r:
        blocks["SU process + states + unindexed"] = ["eps_ps", "temp_C"] + free + ["pct_unindexed_raw"]
    if not a.ml_su:
        blocks.pop("SU process + states + unindexed", None)
    keep = sorted({c for v in blocks.values() for c in v} | {p[0] for p in PROPS} | {"scan_id", "schedule", "outer_fold"})
    sdf = spark.createDataFrame(r[keep])
    # categorical schedule -> one-hot once (a fixed encoding learns nothing from the labels, so no leakage)
    si = StringIndexer(inputCol="schedule", outputCol="sch_idx").fit(sdf)
    sdf = OneHotEncoder(inputCols=["sch_idx"], outputCols=["sch_ohe"]).fit(si.transform(sdf)) \
        .transform(si.transform(sdf)).cache()
    sdf.count()
    grid_vals = [0.0, 0.1, 1.0]
    saved = out / "stageC_spark_nestedcv.csv"
    rows = pd.read_csv(saved).to_dict("records") if saved.exists() else []
    done = {r_["property"] for r_ in rows}
    print(f"  Stage C (Spark ML): Pipeline in {a.outer} x 3 nested CV, ridge regParam grid {grid_vals}")
    for col, sdcol, label in PROPS:
        if label in done:                                  # resume: finished properties are kept
            print(f"    {label:<20} already done: " + "   ".join(
                f"{r_['model'].split()[0]} {r_['nested_cv_r2']:.3f}" for r_ in rows if r_["property"] == label))
            continue
        line = []
        for name, cols in blocks.items():
            va = VectorAssembler(inputCols=cols, outputCol="num")
            sc = StandardScaler(inputCol="num", outputCol="num_s", withMean=True, withStd=True)
            va2 = VectorAssembler(inputCols=["num_s", "sch_ohe"], outputCol="features")
            lr = LinearRegression(featuresCol="features", labelCol=col, elasticNetParam=0.0)
            grid = ParamGridBuilder().addGrid(lr.regParam, grid_vals).build()
            ev = RegressionEvaluator(labelCol=col, predictionCol="prediction", metricName="rmse")
            cv = CrossValidator(estimator=Pipeline(stages=[va, sc, va2, lr]), estimatorParamMaps=grid,
                                evaluator=ev, numFolds=3, seed=124, parallelism=1)
            # parallelism=1: fitting grid points in parallel Python threads triggers a Spark 4.0
            # race ("NumberFormatException: Cannot parse null string") in LinearRegression's summary
            preds, chosen = [], []
            for k in range(a.outer):
                train = sdf.where(F.col("outer_fold") != k)
                test = sdf.where(F.col("outer_fold") == k)
                cvm = cv.fit(train)
                chosen.append(grid_vals[int(np.argmin(cvm.avgMetrics))])
                preds.append(cvm.transform(test).select("scan_id", col, "prediction").toPandas())
            p = pd.concat(preds)
            y, yh = p[col].values, p["prediction"].values
            r2 = 1 - ((y - yh) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            rmse = ev.evaluate(spark.createDataFrame(p))
            rows.append({"property": label, "model": name, "nested_cv_r2": r2, "nested_cv_rmse": rmse,
                         "regParam_chosen": ",".join(str(c) for c in chosen)})
            line.append(f"{name.split()[0]} {r2:.3f}")
        print(f"    {label:<20} " + "   ".join(line), flush=True)
        pd.DataFrame(rows).to_csv(saved, index=False)      # saved per property; a rerun resumes here
    tab = pd.DataFrame(rows)
    spark.stop()
    print("  Reading: nested-CV R2 is out-of-sample after tuning; compare it with the least-squares LOO above.")
    return tab


def figures(m, states, tab, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 200, "savefig.bbox": "tight"})
    cols = ["#D9E1F2", "#8FA3C5", "#C55A11", "#1F3864", "#7F7F7F", "#B00020"]
    r = m.sort_values(["eps_ps", "scan_id"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    bottom = np.zeros(len(r))
    for s in states:
        ax.bar(range(len(r)), r[f"f{s}"], bottom=bottom, color=cols[s % len(cols)], width=0.85, label=f"state {s}")
        bottom += r[f"f{s}"].values
    ax.set_xticks(range(len(r)), r.scan_id, rotation=90, fontsize=5.5)
    ax.set_ylabel("Fraction of points"); ax.set_xlabel("maps, sorted by equivalent strain")
    ax.legend(ncol=len(states), fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.savefig(out / "fig11_state_fractions.png"); plt.close(fig)

    from matplotlib.lines import Line2D

    def bars(sub, fname, title):
        fig, ax = plt.subplots(figsize=(7.6, 2.8))
        models = list(dict.fromkeys(sub.model))
        props = list(dict.fromkeys(sub.property))
        w = 0.8 / len(models)
        for i, mo in enumerate(models):
            v = sub[sub.model == mo].set_index("property").loc[props, "loo_r2"]
            ax.bar(np.arange(len(props)) + (i - (len(models) - 1) / 2) * w, v, w, color=cols[i + 1],
                   label=mo.strip())
        ceil = sub.drop_duplicates("property").set_index("property").loc[props, "noise_ceiling"]
        ax.hlines(ceil, np.arange(len(props)) - 0.42, np.arange(len(props)) + 0.42, color="black", lw=1.6)
        lo = max(0.0, np.floor((min(sub.loo_r2.min(), ceil.min()) - 0.05) * 10) / 10)
        ax.set_xticks(range(len(props)), props); ax.set_ylim(lo, 1.0)    # zoomed: the differences are small
        ax.set_ylabel("Leave-one-condition-out R²")
        h, l = ax.get_legend_handles_labels()
        h.append(Line2D([0], [0], color="black", lw=1.6)); l.append("noise ceiling")
        ax.legend(h, l, fontsize=6.5, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
        if title:
            ax.set_title(title, fontsize=8, pad=28)
        fig.savefig(out / fname); plt.close(fig)

    bars(tab[~tab.model.str.startswith("M")], "fig12_stageC.png", None)
    sub = tab[tab.model.isin(["B1 process", "MA averages only", "MS states only"])]
    if len(sub):
        bars(sub, "fig13_microstructure_only.png", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=None, help="per-point labels from step6 fit, e.g. .../stageA_labels/noq_k4")
    ap.add_argument("--features", default=None)
    ap.add_argument("--conditions", default=None)
    ap.add_argument("--validation", default=None, help="store validation_table.csv (for the unindexed fraction)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--outer", type=int, default=10, help="outer folds of the Spark nested CV")
    ap.add_argument("--spark-ml", action="store_true",
                    help="run ONLY the Spark ML nested-CV version (reads stageB_map_fingerprints.csv from --out)")
    ap.add_argument("--ml-su", action="store_true", help="Spark ML: also run the SU model (slower)")
    ap.add_argument("--c-only", action="store_true",
                    help="rerun only the least-squares Stage C + figures from stageB_map_fingerprints.csv")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.spark_ml or a.c_only:
        m = pd.read_csv(out / "stageB_map_fingerprints.csv")
        states = sorted(int(c[1:]) for c in m.columns if c.startswith("f") and c[1:].isdigit())
        if a.spark_ml:
            stage_c_spark(m, states, out, a)
        else:
            tab, _ = stage_c(m, states, out, a.perm)
            figures(m, states, tab, out)
        return
    m, states = stage_b(a, out)
    tab, _ = stage_c(m, states, out, a.perm)
    figures(m, states, tab, out)
    print(f"  outputs in {out}: stageB_map_fingerprints.csv, stageB_tile_fractions.csv, stageC_results.csv, "
          "fig11_state_fractions.png, fig12_stageC.png, fig13_microstructure_only.png")


if __name__ == "__main__":
    main()
