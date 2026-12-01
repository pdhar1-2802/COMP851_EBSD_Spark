#!/usr/bin/env python3
# =============================================================================
#  step10_classify.py  --  COMP 851: supervised ML on big data, three approaches
#  (Assignment 06 design applied to the project's own data)
#
#  QUESTION  From a point's local deformation features alone, can we predict
#  whether it sits next to an unindexed point (where the microscope failed)?
#  This turns the F3/F4 finding (indexing fails where the lattice is distorted)
#  into a predictive, out-of-sample test.
#    label     1 if the point touches an unindexed point (within one pixel ring), else 0
#    features  kam_deg, log GROD, log GOS, log grain size, d_gb_norm  (numeric)
#              schedule 3-3 / 4-2 / AR                                (categorical)
#    NOT used  pattern quality (band contrast, MAD): poor patterns next to failed
#              points would make the task trivial (F4)
#
#  THREE APPROACHES on the SAME sample, folds and hyperparameter grid:
#    A1  scikit-learn + pandas, sequential: three decision trees, each trained on
#        one third of the training folds, majority vote
#    A2  Spark MLlib + Spark DataFrame, GLOBAL: the same three-tree ensemble with
#        MLlib DecisionTreeClassifier
#    A3  LOCAL: Spark RDD, training data split into P partitions; mapPartitions
#        trains one scikit-learn tree per partition (P models), majority vote;
#        repeated for several P to show the effect of partitions / number of models
#
#  VALIDATION  10 x 2 nested cross-validation, GROUPED BY MAP: the 10 outer test
#  folds each hold whole maps (no point from a test map is ever seen in training);
#  inside each training set, 2 inner folds (also whole maps) choose the
#  hyperparameters. Pipelines: one-hot encoding of the categorical schedule and
#  standardisation of the numeric features, then the tree (Assignment 06 bonus).
#
#  HYPERPARAMETERS of a decision tree (Assignment 06 asks for three and their roles)
#    max_depth        how many questions deep the tree may grow (complexity; tuned)
#    min_samples_leaf how many training points a leaf must hold (smoothing; tuned)
#                     (MLlib: minInstancesPerNode)
#    criterion        how a split is scored, Gini or entropy (impurity; fixed: Gini)
#  Class imbalance: every point is weighted so both classes count equally, the
#  same weights in all three approaches.
#
#  METRICS (on the pooled outer-test predictions): accuracy, balanced accuracy,
#  F1 (positive class), ROC AUC; wall time of the whole nested CV per approach.
#
#  USAGE
#    python step10_classify.py --features /content/features --out {BASE}/class_out --exclude 4-2_10_400
#    options: --per-map 10000 (sample size per map), --partitions 3 6 12 24, --approaches 1 2 3
# =============================================================================
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

NUM = ["kam_deg", "log_grod", "log_gos", "log_ecd", "d_gb_norm"]
CAT = ["schedule"]
EPS = 0.1
GRID = {"max_depth": [4, 8, 12], "min_leaf": [1, 50]}


# ---------------------------------------------------------------------------
def sk_pipeline(seed):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                             ("num", StandardScaler(), NUM)])
    return Pipeline([("pre", pre), ("clf", DecisionTreeClassifier(criterion="gini", random_state=seed))])


def sk_fit(df, seed):
    """One scikit-learn tree with 2-fold inner HPO (folds = the 'inner' map groups)."""
    from sklearn.model_selection import GridSearchCV, PredefinedSplit
    grid = {"clf__max_depth": GRID["max_depth"], "clf__min_samples_leaf": GRID["min_leaf"]}
    X, y, w = df[CAT + NUM], df.label.values, df.w.values
    if df.inner.nunique() == 2 and len(np.unique(y)) == 2:
        gs = GridSearchCV(sk_pipeline(seed), grid, cv=PredefinedSplit(df.inner.values), scoring="roc_auc",
                          refit=True, n_jobs=1)
        gs.fit(X, y, clf__sample_weight=w)
        return gs.best_estimator_, gs.best_params_
    m = sk_pipeline(seed).set_params(clf__max_depth=8, clf__min_samples_leaf=50)   # fallback: no inner CV possible
    return m.fit(X, y, clf__sample_weight=w), {"fallback": True}


def vote(probs):
    """Ensemble: majority vote of the members' labels; mean probability as the score (for AUC)."""
    P = np.vstack(probs)
    return (P >= 0.5).mean(axis=0) >= 0.5, P.mean(axis=0)


def metrics(y, yhat, score):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
    return {"accuracy": accuracy_score(y, yhat), "balanced_accuracy": balanced_accuracy_score(y, yhat),
            "f1": f1_score(y, yhat, zero_division=0),
            "auc": roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan}


# ---------------------------------------------------------------------------
def prepare(spark, a):
    """Spark: read the feature table, build label and inputs, balanced sample per map,
    assign map-level outer/inner folds and the 3 ensemble parts; return pandas."""
    from pyspark.sql import functions as F
    f = spark.read.parquet(a.features)
    if a.exclude:
        f = f.where(~F.col("scan_id").isin(a.exclude))
    f = (f.withColumn("label", (F.col("d_un_um") <= F.col("step_um") * 1.01).cast("int"))
          .withColumn("schedule", F.when(F.col("scan_id") == "AR", F.lit("AR")).otherwise(F.substring("scan_id", 1, 3)))
          .withColumn("log_grod", F.log(F.col("grod_deg") + EPS)).withColumn("log_gos", F.log(F.col("gos_deg") + EPS))
          .select("scan_id", "schedule", *NUM, "label"))
    counts = {r["scan_id"]: r["count"] for r in f.groupBy("scan_id").count().collect()}
    frac = {k: min(1.0, a.per_map / v) for k, v in counts.items()}
    t = time.perf_counter()
    pdf = f.sampleBy("scan_id", fractions=frac, seed=7).toPandas()
    t_s = time.perf_counter() - t
    maps = list(np.random.default_rng(11).permutation(sorted(counts)))
    pos = {m: i for i, m in enumerate(maps)}
    pdf["outer"] = pdf.scan_id.map(lambda m: pos[m] % a.outer)
    pdf["inner"] = pdf.scan_id.map(lambda m: (pos[m] // a.outer) % 2)
    pdf["part"] = np.random.default_rng(3).integers(0, 3, len(pdf))
    rate = pdf.label.mean()
    pdf["w"] = np.where(pdf.label == 1, 0.5 / rate, 0.5 / (1 - rate))          # balanced class weights
    total = sum(counts.values())
    print(f"  data: {total:,} labelled points in {len(counts)} maps; positive (touching unindexed) "
          f"{100 * rate:.1f}% in the sample; sample {len(pdf):,} points ({a.per_map:,} per map) taken in {t_s:.1f} s")
    return pdf, total


# ---------------------------------------------------------------------------
def approach1(pdf, a):
    rows, folds, imps = [], [], []
    t0 = time.perf_counter()
    for k in range(a.outer):
        tr, te = pdf[pdf.outer != k], pdf[pdf.outer == k]
        t = time.perf_counter()
        probs, params = [], []
        for p in range(3):
            m, bp = sk_fit(tr[tr.part == p], seed=100 + p)
            probs.append(m.predict_proba(te[CAT + NUM])[:, 1])
            params.append(bp)
            names = m.named_steps["pre"].get_feature_names_out()
            imps.append(pd.Series(m.named_steps["clf"].feature_importances_, index=names))
        yhat, score = vote(probs)
        folds.append({"approach": "A1 scikit-learn sequential", "partitions": 3, "fold": k,
                      "fold_s": time.perf_counter() - t, **metrics(te.label.values, yhat, score), "params": str(params)})
        rows.append(pd.DataFrame({"y": te.label.values, "yhat": yhat, "score": score}))
    wall = time.perf_counter() - t0
    p = pd.concat(rows)
    imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
    return {"approach": "A1 scikit-learn sequential", "partitions": 3, "models": 3, "wall_s": wall,
            **metrics(p.y, p.yhat, p.score)}, folds, imp


def approach2(spark, pdf, a):
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import DecisionTreeClassifier
    from pyspark.ml.evaluation import BinaryClassificationEvaluator
    from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
    from pyspark.ml.functions import vector_to_array
    from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
    from pyspark.sql import functions as F
    sdf = spark.createDataFrame(pdf[["scan_id", "schedule", *NUM, "label", "outer", "inner", "part", "w"]]).cache()
    sdf.count()
    rows, folds = [], []
    t0 = time.perf_counter()
    for k in range(a.outer):
        t = time.perf_counter()
        te = sdf.where(F.col("outer") == k)
        te_pd = None
        probs = []
        for p in range(3):
            tr = sdf.where((F.col("outer") != k) & (F.col("part") == p))
            dt = DecisionTreeClassifier(labelCol="label", featuresCol="features", weightCol="w", seed=100 + p,
                                        impurity="gini")
            pipe = Pipeline(stages=[
                StringIndexer(inputCol="schedule", outputCol="sch_idx", handleInvalid="keep"),
                OneHotEncoder(inputCols=["sch_idx"], outputCols=["sch_ohe"], handleInvalid="keep"),
                VectorAssembler(inputCols=NUM, outputCol="num"),
                StandardScaler(inputCol="num", outputCol="num_s", withMean=True, withStd=True),
                VectorAssembler(inputCols=["sch_ohe", "num_s"], outputCol="features"),
                dt])
            grid = (ParamGridBuilder().addGrid(dt.maxDepth, GRID["max_depth"])
                    .addGrid(dt.minInstancesPerNode, GRID["min_leaf"]).build())
            cv = CrossValidator(estimator=pipe, estimatorParamMaps=grid, foldCol="inner", numFolds=2, parallelism=1,
                                evaluator=BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC"))
            model = cv.fit(tr)
            pr = (model.transform(te).withColumn("p1", vector_to_array("probability")[1])
                  .select("label", "p1").toPandas())
            te_pd = pr if te_pd is None else te_pd
            probs.append(pr.p1.values)
        yhat, score = vote(probs)
        folds.append({"approach": "A2 Spark MLlib global", "partitions": 3, "fold": k,
                      "fold_s": time.perf_counter() - t, **metrics(te_pd.label.values, yhat, score)})
        rows.append(pd.DataFrame({"y": te_pd.label.values, "yhat": yhat, "score": score}))
        print(f"    A2 fold {k + 1}/{a.outer} done ({folds[-1]['fold_s']:.0f} s)", flush=True)
    wall = time.perf_counter() - t0
    sdf.unpersist()
    p = pd.concat(rows)
    return {"approach": "A2 Spark MLlib global", "partitions": 3, "models": 3, "wall_s": wall,
            **metrics(p.y, p.yhat, p.score)}, folds


def approach3(spark, pdf, a, P):
    """LOCAL: RDD partitions, one scikit-learn tree per partition via mapPartitions."""
    from pyspark.sql import functions as F
    cols = ["schedule", *NUM, "label", "inner", "w", "outer"]
    sdf = spark.createDataFrame(pdf[cols]).cache()
    sdf.count()

    def train_partition(it):
        part = pd.DataFrame([r.asDict() for r in it])
        if len(part) < 50 or part.label.nunique() < 2:
            return iter([])
        m, bp = sk_fit(part, seed=len(part))
        return iter([pickle.dumps(m)])

    rows, folds = [], []
    t0 = time.perf_counter()
    for k in range(a.outer):
        t = time.perf_counter()
        tr = sdf.where(F.col("outer") != k).repartition(P)
        models = [pickle.loads(b) for b in tr.rdd.mapPartitions(train_partition).collect()]
        te = pdf[pdf.outer == k]
        probs = [m.predict_proba(te[CAT + NUM])[:, 1] for m in models]
        yhat, score = vote(probs)
        folds.append({"approach": "A3 local RDD ensemble", "partitions": P, "fold": k,
                      "fold_s": time.perf_counter() - t, "models": len(models), **metrics(te.label.values, yhat, score)})
        rows.append(pd.DataFrame({"y": te.label.values, "yhat": yhat, "score": score}))
    wall = time.perf_counter() - t0
    sdf.unpersist()
    p = pd.concat(rows)
    return {"approach": "A3 local RDD ensemble", "partitions": P, "models": int(np.median([f["models"] for f in folds])),
            "wall_s": wall, **metrics(p.y, p.yhat, p.score)}, folds


# ---------------------------------------------------------------------------
def figure(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 200, "savefig.bbox": "tight"})
    r3 = res[res.approach.str.startswith("A3")].sort_values("partitions")
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.9))
    for i, (metric, lab) in enumerate((("balanced_accuracy", "balanced accuracy"), ("auc", "ROC AUC"))):
        if len(r3):
            ax[i].plot(r3.partitions, r3[metric], "o-", color="#1F3864", label="A3 local (RDD), P models")
        for appr, c in (("A1", "#C55A11"), ("A2", "#7F7F7F")):
            v = res[res.approach.str.startswith(appr)]
            if len(v):
                ax[i].axhline(v[metric].iloc[0], color=c, ls="--", lw=1, label=v.approach.iloc[0])
        ax[i].set_xscale("log", base=2); ax[i].set_xlabel("number of partitions (= models in A3)")
        ax[i].set_ylabel(lab)
    ax[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig15_partitions.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--per-map", type=int, default=10_000)
    ap.add_argument("--outer", type=int, default=10)
    ap.add_argument("--partitions", type=int, nargs="*", default=[3, 6, 12, 24])
    ap.add_argument("--approaches", nargs="*", default=["1", "2", "3"])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master(f"local[{a.workers}]").appName("classify")
             .config("spark.driver.memory", "8g").config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    print(f"Spark {spark.version}, local[{a.workers}]; {a.outer} x 2 nested CV grouped by map; grid {GRID}")
    pdf, total = prepare(spark, a)
    res, folds = [], []

    def save():
        pd.DataFrame(res).to_csv(out / "class_results.csv", index=False)
        pd.DataFrame(folds).to_csv(out / "class_folds.csv", index=False)

    def show(r):
        print(f"  {r['approach']:<28} P={r['partitions']:<3} models {r['models']:<3} wall {r['wall_s']:7.1f} s  "
              f"acc {r['accuracy']:.3f}  bal.acc {r['balanced_accuracy']:.3f}  F1 {r['f1']:.3f}  AUC {r['auc']:.3f}",
              flush=True)

    if "1" in a.approaches:
        r, f_, imp = approach1(pdf, a)
        res.append(r); folds += f_; show(r); save()
        imp.to_csv(out / "class_feature_importance.csv", header=["importance"])
        print("    feature importance (A1, mean over trees): "
              + ", ".join(f"{k.split('__')[-1]} {v:.2f}" for k, v in imp.head(6).items()))
    if "3" in a.approaches:
        for P in a.partitions:
            r, f_ = approach3(spark, pdf, a, P)
            res.append(r); folds += f_; show(r); save()
    if "2" in a.approaches:
        r, f_ = approach2(spark, pdf, a)
        res.append(r); folds += f_; show(r); save()
    spark.stop()
    t = pd.DataFrame(res)
    print("\n  performance (pooled outer-test predictions) and wall time, same data, folds and grid:")
    print("    " + t[["approach", "partitions", "models", "accuracy", "balanced_accuracy", "f1", "auc", "wall_s"]]
          .round(3).to_string(index=False).replace("\n", "\n    "))
    print(f"  chance level: balanced accuracy 0.5, AUC 0.5; positive rate {pdf.label.mean():.3f}")
    figure(t, out)
    print(f"  outputs in {out}: class_results.csv, class_folds.csv, class_feature_importance.csv, fig15_partitions.png")


if __name__ == "__main__":
    main()
