#!/usr/bin/env python3
# =============================================================================
#  step8_predictor.py  --  COMP 851: a saved, reusable property predictor
#
#  BUILD  (once)  collects everything needed to go from a NEW map's feature table
#  to predicted properties, into one small file (predictor.json):
#    1. the Stage A scaling (mean and SD of each k-means feature) -- recomputed
#       with Spark in one pass over the training points
#    2. the 4 k-means centres, ordered like the states in the report (by GROD)
#    3. CHECK: re-assigning points of a few maps with (1)+(2) must reproduce
#       their Stage A labels; the agreement is printed
#    4. linear models fitted on ALL training conditions:
#         S   process + states   (strain, temperature, schedule, state fractions)
#         MS  states only        (no processing information)
#         B2  process + averages (the conventional route, for comparison)
#       with each model's leave-one-out RMSE as its honest uncertainty, and the
#       range of the training data (predictions outside it are flagged)
#
#  FORWARD  processing condition -> predicted microstructure and properties:
#    temperature + strain (or actual reduction) + schedule
#      -> state fractions (modelled as log-ratios to state 1, so fractions stay in
#         0..1 and sum to 1) and map-mean KAM and GROD
#      -> properties two ways: DIRECT (process -> property, model B1) and CHAINED
#         (process -> predicted states -> property, model MS). Agreement between
#         the two is a consistency check. Every number carries its leave-one-out
#         error; conditions outside the training window are flagged.
#
#  PREDICT  new map -> assign every point to a state -> state fractions ->
#  predicted YS, UTS, elongations, hardness, each +/- its leave-one-out RMSE.
#  Needs no Spark: one map fits in memory (pyarrow + NumPy).
#
#  USAGE
#    python step8_predictor.py build --features /content/features \
#        --labels {BASE}/stageA_labels/noq_k4 --centres {BASE}/stageA_out/stageA_centres_noq_k4.csv \
#        --bc {BASE}/stageBC_out --exclude 4-2_10_400 --out {BASE}/predictor.json
#    python step8_predictor.py predict --predictor {BASE}/predictor.json --features /content/features \
#        --scan 3-3_30_1000 [--eps 0.452 --temp 1000 --schedule 3-3] [--conditions {BASE}/conditions.csv]
#    python step8_predictor.py forward --predictor {BASE}/predictor.json --temp 900 --reduction 25 --schedule 4-2
# =============================================================================
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATS = ["kam_deg", "log_grod", "log_gos", "log_ecd", "d_gb_norm"]     # the 'noq' set, D26
EPS = 0.1                                                               # same log offset as step6
PROPS = [("ys_mpa", "YS (MPa)"), ("uts_mpa", "UTS (MPa)"), ("uniform_e_pct", "Uniform elong. (%)"),
         ("e_break_pct", "Elong. at break (%)"), ("hardness", "Hardness")]
MODELS = {"S": ("S  process + states", ["eps_ps", "temp_C", "is_42", "STATES"]),
          "MS": ("MS states only", ["STATES"]),
          "B2": ("B2 process + averages", ["eps_ps", "temp_C", "is_42", "mean_kam", "mean_grod"])}


FLOOR = 1e-3                                  # fractions below this are floored before taking log-ratios
REF = 1                                       # reference state for log-ratios (present in every map)


def eps_from_reduction(pct):
    """Plane-strain equivalent strain from thickness reduction (identical to eps_PS in the master database)."""
    return 2 / np.sqrt(3) * np.log(1 / (1 - pct / 100))


def process_design(eps, temp, is42):
    """Inputs of the forward state model: strain, temperature, schedule, strain x temperature
    (recovery at high temperature weakens the effect of strain)."""
    eps, temp, is42 = np.atleast_1d(eps).astype(float), np.atleast_1d(temp).astype(float), np.atleast_1d(is42).astype(float)
    return np.c_[np.ones(len(eps)), eps, temp / 1000, is42, eps * temp / 1000]


def to_alr(F):
    F = np.maximum(F, FLOOR)
    F = F / F.sum(axis=1, keepdims=True)
    return np.log(np.delete(F, REF, axis=1) / F[:, [REF]])


def from_alr(Z, k):
    E = np.exp(Z)
    E = np.insert(E, REF, 1.0, axis=1)
    return E / E.sum(axis=1, keepdims=True)


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def transform(df):
    """Raw feature-table columns -> the k-means feature matrix (before scaling)."""
    return np.c_[df.kam_deg, np.log(df.grod_deg + EPS), np.log(df.gos_deg + EPS), df.log_ecd, df.d_gb_norm]


def assign(Z, centres):
    d = ((Z[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1)


def read_map(features, scan):
    import pyarrow.dataset as pds
    ds = pds.dataset(features, format="parquet", partitioning="hive")
    cols = ["ix", "iy", "kam_deg", "grod_deg", "gos_deg", "log_ecd", "d_gb_norm"]
    return ds.to_table(columns=cols, filter=pds.field("scan_id") == scan).to_pandas()


# ---------------------------------------------------------------------------
def build(a):
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    spark = (SparkSession.builder.master("local[2]").appName("predictor").config("spark.driver.memory", "6g")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    f = spark.read.parquet(a.features)
    if a.exclude:
        f = f.where(~F.col("scan_id").isin(a.exclude))
    f = f.withColumn("log_grod", F.log(F.col("grod_deg") + EPS)).withColumn("log_gos", F.log(F.col("gos_deg") + EPS))
    # 1. scaling, one pass (StandardScaler uses the sample SD; so does stddev_samp)
    st = f.agg(*[F.avg(c).alias(f"m_{c}") for c in FEATS], *[F.stddev_samp(c).alias(f"s_{c}") for c in FEATS]
               ).collect()[0].asDict()
    mean = np.array([st[f"m_{c}"] for c in FEATS])
    sd = np.array([st[f"s_{c}"] for c in FEATS])
    # 2. centres (scaled units), ordered by GROD like the report's states
    c = pd.read_csv(a.centres)
    C = c[FEATS].values
    order = np.argsort(C[:, FEATS.index("log_grod")] * sd[1] + mean[1])
    C = C[order]
    print(f"  scaling from {f.count():,} points; {len(C)} centres ordered by GROD "
          f"(raw k-means ids {[int(i) for i in order]} -> states 0..{len(C) - 1})")
    # 3. check: re-assignment must reproduce the Stage A labels
    lab = spark.read.parquet(a.labels)
    maps = sorted(r[0] for r in f.select("scan_id").distinct().collect())[: a.check_maps]
    chk = (f.where(F.col("scan_id").isin(maps)).select("scan_id", "ix", "iy", "kam_deg", "grod_deg", "gos_deg",
                                                        "log_ecd", "d_gb_norm")
           .join(lab.where(F.col("scan_id").isin(maps)).select("scan_id", "ix", "iy", "state"), ["scan_id", "ix", "iy"])
           .toPandas())
    pred = assign((transform(chk) - mean) / sd, C)
    agree = float((pred == chk.state.values).mean())
    print(f"  check on {len(maps)} maps ({len(chk):,} points): re-assignment reproduces Stage A labels for "
          f"{100 * agree:.2f}% of points")
    spark.stop()

    # 4. models on all training conditions
    bc = Path(a.bc)
    m = pd.read_csv(bc / "stageB_map_fingerprints.csv")
    res = pd.read_csv(bc / "stageC_results.csv")
    r = m[(m.scan_id != "AR") & m.temp_C.notna()].reset_index(drop=True).copy()
    r["is_42"] = r.scan_id.str.startswith("4-2").astype(float)
    free = [f"f{s}" for s in range(1, len(C))]
    models = {}
    for key, (name, spec) in MODELS.items():
        cols = [x for s in spec for x in (free if s == "STATES" else [s])]
        X = np.c_[np.ones(len(r)), r[cols].values]
        props = {}
        for col, label in PROPS:
            beta, *_ = np.linalg.lstsq(X, r[col].values.astype(float), rcond=None)
            row = res[(res.property == label) & (res.model == name)]
            props[col] = {"label": label, "intercept": float(beta[0]), "coef": [float(b) for b in beta[1:]],
                          "loo_r2": float(row.loo_r2.iloc[0]) if len(row) else None,
                          "loo_rmse": float(row.loo_rmse.iloc[0]) if len(row) else None}
        models[key] = {"name": name, "inputs": cols, "properties": props,
                       "train_range": {c_: [float(r[c_].min()), float(r[c_].max())] for c_ in cols}}
    # 5. FORWARD models: process -> states (log-ratios), -> mean KAM/GROD, -> properties
    k = len(C)
    Fr = r[[f"f{s_}" for s_ in range(k)]].values
    Xp = process_design(r.eps_ps.values, r.temp_C.values, r.is_42.values)
    n = len(r)
    loo_F = np.zeros_like(Fr)
    loo_avg = np.zeros((n, 2))
    loo_direct = {col: np.zeros(n) for col, _ in PROPS}
    loo_chain = {col: np.zeros(n) for col, _ in PROPS}
    Xb1 = np.c_[np.ones(n), r[["eps_ps", "temp_C", "is_42"]].values]
    avg = r[["mean_kam", "mean_grod"]].values
    for i in range(n):
        tr = np.arange(n) != i
        Bz = ols(Xp[tr], to_alr(Fr[tr]))
        loo_F[i] = from_alr(Xp[[i]] @ Bz, k)[0]
        loo_avg[i] = Xp[i] @ ols(Xp[tr], avg[tr])
        Xms_tr = np.c_[np.ones(tr.sum()), Fr[tr][:, 1:]]
        for col, _ in PROPS:
            y = r[col].values.astype(float)
            loo_direct[col][i] = Xb1[i] @ ols(Xb1[tr], y[tr])
            loo_chain[col][i] = np.r_[1.0, loo_F[i][1:]] @ ols(Xms_tr, y[tr])

    def r2(y, p):
        return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())

    def rmse(y, p):
        return float(np.sqrt(((y - p) ** 2).mean()))

    Bz_all = ols(Xp, to_alr(Fr))
    forward = {
        "state_model": {"design": "1, eps, T/1000, is_42, eps*T/1000", "reference_state": REF, "floor": FLOOR,
                        "coef_alr": Bz_all.tolist(),
                        "loo_r2": [r2(Fr[:, s_], loo_F[:, s_]) for s_ in range(k)],
                        "loo_rmse": [rmse(Fr[:, s_], loo_F[:, s_]) for s_ in range(k)]},
        "average_model": {"names": ["mean_kam", "mean_grod"], "coef": ols(Xp, avg).tolist(),
                          "loo_r2": [r2(avg[:, j], loo_avg[:, j]) for j in range(2)],
                          "loo_rmse": [rmse(avg[:, j], loo_avg[:, j]) for j in range(2)]},
        "direct": {col: {"label": lab_, "coef": ols(Xb1, r[col].values.astype(float)).tolist(),
                         "loo_r2": r2(r[col].values, loo_direct[col]), "loo_rmse": rmse(r[col].values, loo_direct[col])}
                   for col, lab_ in PROPS},
        "chained": {col: {"label": lab_, "loo_r2": r2(r[col].values, loo_chain[col]),
                          "loo_rmse": rmse(r[col].values, loo_chain[col])} for col, lab_ in PROPS},
        "train_range": {"eps_ps": [float(r.eps_ps.min()), float(r.eps_ps.max())],
                        "temp_C": [float(r.temp_C.min()), float(r.temp_C.max())],
                        "temps_tested": sorted(float(t_) for t_ in r.temp_C.unique())},
    }
    print("  forward models (process -> microstructure -> properties), leave-one-out:")
    print("    state fractions R2: " + ", ".join(f"state {s_} {v:.2f}" for s_, v in enumerate(forward["state_model"]["loo_r2"]))
          + "   RMSE: " + ", ".join(f"{v:.3f}" for v in forward["state_model"]["loo_rmse"]))
    print("    mean KAM R2 {:.2f}, mean GROD R2 {:.2f}".format(*forward["average_model"]["loo_r2"]))
    for col, lab_ in PROPS:
        print(f"    {lab_:<20} direct R2 {forward['direct'][col]['loo_r2']:.2f} (RMSE {forward['direct'][col]['loo_rmse']:.1f})"
              f"   chained R2 {forward['chained'][col]['loo_r2']:.2f} (RMSE {forward['chained'][col]['loo_rmse']:.1f})")

    pj = {"description": "SS316L EBSD -> local deformation states -> properties (COMP 851, Stage A-C)",
          "features": FEATS, "log_offset_deg": EPS, "scaler_mean": mean.tolist(), "scaler_sd": sd.tolist(),
          "centres_scaled": C.tolist(), "label_check_agreement": agree, "n_training_conditions": len(r),
          "excluded": a.exclude, "models": models, "forward": forward}
    Path(a.out).write_text(json.dumps(pj, indent=1))
    print(f"  predictor saved: {a.out}")
    for key, mm in models.items():
        print(f"    {key:<3} {mm['name']:<24} LOO R2: " + ", ".join(
            f"{v['label'].split(' (')[0]} {v['loo_r2']:.2f}" for v in mm["properties"].values() if v["loo_r2"] is not None))


# ---------------------------------------------------------------------------
def predict(a):
    pj = json.loads(Path(a.predictor).read_text())
    mean, sd, C = np.array(pj["scaler_mean"]), np.array(pj["scaler_sd"]), np.array(pj["centres_scaled"])
    cond = pd.read_csv(a.conditions).set_index("scan_id") if a.conditions else None
    for scan in a.scan:
        d = read_map(a.features, scan)
        if d.empty:
            print(f"  {scan}: no rows in {a.features}")
            continue
        st = assign((transform(d) - mean) / sd, C)
        frac = np.bincount(st, minlength=len(C)) / len(st)
        inputs = {f"f{s}": frac[s] for s in range(len(C))}
        inputs["mean_kam"], inputs["mean_grod"] = float(d.kam_deg.mean()), float(d.grod_deg.mean())
        eps, temp, sch = a.eps, a.temp, a.schedule
        if cond is not None and scan in cond.index:
            eps = eps if eps is not None else cond.loc[scan, "eps_ps"]
            temp = temp if temp is not None else cond.loc[scan, "temp_C"]
            sch = sch or scan[:3]
        if eps is not None and temp is not None and sch:
            inputs.update({"eps_ps": float(eps), "temp_C": float(temp), "is_42": float(str(sch).startswith("4-2"))})
        print(f"\n  {scan}: {len(d):,} points; state fractions " + "  ".join(f"{s}: {frac[s]:.3f}" for s in range(len(C))))
        if scan in pj.get("excluded", []):
            print("    note: this map was excluded from training")
        for key, mm in pj["models"].items():
            if not all(c_ in inputs for c_ in mm["inputs"]):
                print(f"    {key:<3} {mm['name']:<24} skipped (needs {', '.join(c_ for c_ in mm['inputs'] if c_ not in inputs)})")
                continue
            x = np.array([inputs[c_] for c_ in mm["inputs"]])
            out_of_range = [c_ for c_ in mm["inputs"] if not (mm["train_range"][c_][0] <= inputs[c_] <= mm["train_range"][c_][1])]
            parts = []
            for col, p in mm["properties"].items():
                yhat = p["intercept"] + float(np.dot(p["coef"], x))
                unc = f" ± {p['loo_rmse']:.1f}" if p["loo_rmse"] else ""
                actual = f" (measured {cond.loc[scan, col]:.1f})" if cond is not None and scan in cond.index else ""
                parts.append(f"{p['label']}: {yhat:.1f}{unc}{actual}")
            print(f"    {key:<3} {mm['name']:<24} " + " | ".join(parts)
                  + (f"   [outside training range: {', '.join(out_of_range)}]" if out_of_range else ""))
    print("\n  Uncertainty = leave-one-out RMSE of the model. For a map that was in the training set the")
    print("  'measured' values were seen during fitting, so that comparison is only a sanity check.")


def forward(a):
    pj = json.loads(Path(a.predictor).read_text())
    fw = pj.get("forward")
    if fw is None:
        raise SystemExit("this predictor.json has no forward models: rerun 'build' with the current script")
    eps = a.strain if a.strain is not None else eps_from_reduction(a.reduction)
    is42 = float(str(a.schedule).startswith("4-2"))
    k = len(pj["centres_scaled"])
    sm = fw["state_model"]
    Xp = process_design(eps, a.temp, is42)
    Fp = from_alr(Xp @ np.array(sm["coef_alr"]), k)[0]
    av = Xp[0] @ np.array(fw["average_model"]["coef"])
    rng_ = fw["train_range"]
    flags = []
    if not rng_["eps_ps"][0] <= eps <= rng_["eps_ps"][1]:
        flags.append(f"strain {eps:.3f} outside {rng_['eps_ps'][0]:.3f}-{rng_['eps_ps'][1]:.3f}")
    if not rng_["temp_C"][0] <= a.temp <= rng_["temp_C"][1]:
        flags.append(f"temperature {a.temp:g} C outside {rng_['temp_C'][0]:g}-{rng_['temp_C'][1]:g} C")
    elif a.temp not in rng_["temps_tested"]:
        flags.append(f"temperature {a.temp:g} C lies between tested temperatures {rng_['temps_tested']} (interpolation)")
    print(f"\n  condition: {a.temp:g} C, strain eps_PS = {eps:.3f}"
          + (f" (= {a.reduction:g}% reduction)" if a.reduction is not None else "") + f", schedule {a.schedule}")
    for f_ in flags:
        print(f"    WARNING: {f_}")
    print("  predicted microstructure (± leave-one-out error):")
    names = ["nearly strain-free", "moderately deformed, large grains", "high local misorientation, small grains",
             "heavily deformed large grains"]
    for s_ in range(k):
        print(f"    state {s_}  {Fp[s_]:.3f} ± {sm['loo_rmse'][s_]:.3f}   ({names[s_] if s_ < len(names) else ''})")
    print(f"    mean KAM {av[0]:.2f} ± {fw['average_model']['loo_rmse'][0]:.2f} deg,"
          f"  mean GROD {av[1]:.2f} ± {fw['average_model']['loo_rmse'][1]:.2f} deg")
    print("  predicted properties: direct (process -> property) | chained (process -> states -> property)")
    ms = pj["models"]["MS"]["properties"]
    for col, d in fw["direct"].items():
        direct = float(np.dot(d["coef"], [1.0, eps, a.temp, is42]))
        chained = ms[col]["intercept"] + float(np.dot(ms[col]["coef"], Fp[1:]))
        ch = fw["chained"][col]
        print(f"    {d['label']:<20} {direct:8.1f} ± {d['loo_rmse']:.1f}   |   {chained:8.1f} ± {ch['loo_rmse']:.1f}")
    if a.conditions:
        c = pd.read_csv(a.conditions)
        c = c[(c.scan_id != "AR") & c.temp_C.notna()]
        if "exclude" in c:
            c = c[~c.exclude.astype(bool)]
        c["dist"] = np.hypot((c.eps_ps - eps) / 0.2, (c.temp_C - a.temp) / 200) + (c.scan_id.str[:3] != a.schedule) * 0.5
        near = c.nsmallest(3, "dist")
        print("  nearest measured conditions (for orientation):")
        for _, row in near.iterrows():
            print(f"    {row.scan_id:<12} eps {row.eps_ps:.3f}  YS {row.ys_mpa:.0f}  UTS {row.uts_mpa:.0f}  "
                  f"uniform elong. {row.uniform_e_pct:.1f}  hardness {row.hardness:.0f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--features", required=True)
    b.add_argument("--labels", required=True)
    b.add_argument("--centres", required=True)
    b.add_argument("--bc", required=True, help="stageBC_out folder (fingerprints + Stage C results)")
    b.add_argument("--exclude", nargs="*", default=[])
    b.add_argument("--check-maps", type=int, default=3)
    b.add_argument("--out", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--predictor", required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--scan", nargs="+", required=True)
    p.add_argument("--eps", type=float, default=None)
    p.add_argument("--temp", type=float, default=None)
    p.add_argument("--schedule", default=None)
    p.add_argument("--conditions", default=None)
    fwd = sub.add_parser("forward")
    fwd.add_argument("--predictor", required=True)
    fwd.add_argument("--temp", type=float, required=True, help="rolling temperature, deg C")
    g = fwd.add_mutually_exclusive_group(required=True)
    g.add_argument("--strain", type=float, help="plane-strain equivalent strain eps_PS")
    g.add_argument("--reduction", type=float, help="ACTUAL thickness reduction in percent")
    fwd.add_argument("--schedule", required=True, choices=["3-3", "4-2"])
    fwd.add_argument("--conditions", default=None, help="conditions.csv, to list the nearest measured conditions")
    a = ap.parse_args()
    {"build": build, "predict": predict, "forward": forward}[a.cmd](a)


if __name__ == "__main__":
    main()
