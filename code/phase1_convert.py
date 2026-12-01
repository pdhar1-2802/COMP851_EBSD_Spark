#!/usr/bin/env python3
# =============================================================================
#  phase1_convert.py  --  COMP 851, Phase 1, Step 2
#
#  WHAT THIS DOES
#  --------------
#  For every map listed in inventory.csv (Step 1 output):
#
#    1. GATE    on the PROCESSED branch -- rebuild KAM, grains and GOS and
#               compare with AZtec's own stored per-pixel results, exactly as
#               in Stage 0. This proves the maths on every map, not just one.
#    2. FEATURES on the RAW branch      -- the uniform "no post-processing"
#               protocol (decision D14). KAM, grain labels, GROD, GOS computed
#               with FIXED settings: 10 deg grains, 10-pixel minimum, 5 deg KAM
#               ceiling, identical for all 41 maps.
#    3. WRITE   a Hive-partitioned Parquet store:
#                 points/scan_id=<id>/tile_id=<0..11>/part-0.parquet  one row per point
#                 grains/scan_id=<id>/part-0.parquet                  one row per grain
#                 manifest/<id>.json                                  gate + summary
#               and, at the end, validation_table.csv (one row per map).
#
#  For the 32 maps with no cleanup, raw == processed, so the gate result IS
#  the feature result and nothing is computed twice. For the 9 cleaned maps
#  both are computed, and the difference (raw minus processed) is recorded:
#  that quantifies what AZtec cleanup did to KAM and GOS.
#
#  WHY PARQUET, AND WHY PARTITIONED
#  --------------------------------
#  HDF5 cannot be split: one file, one reader. Parquet stores each column
#  separately (a query reads only the columns it needs) and the folder names
#  carry scan_id and tile_id, so a query filtered on them skips whole folders
#  without opening them. That is what makes the store usable by Spark.
#
#  TWO ENGINES
#  -----------
#    --engine local   one map after another in plain Python (the baseline)
#    --engine spark   Spark distributes maps across cores: a parallel MAP over
#                     files. Each task converts one file and writes its own
#                     partitions; no data moves between tasks (no shuffle).
#  Every run appends its wall-clock time to runs.csv, so the two can be
#  compared directly -- the first scaling measurement of the project.
#
#  USAGE
#    python phase1_convert.py --h5dir H5DIR --inventory phase1_out/inventory.csv \
#                             --out STORE --only 4-2_30_1000          # one map first
#    python phase1_convert.py ... --engine local                      # all maps
#    python phase1_convert.py ... --engine spark --workers 2 --force  # all, via Spark
#  Finished maps are skipped on re-runs unless --force is given, so a
#  disconnected Colab session can simply be restarted.
# =============================================================================

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

# Fixed analysis settings for the FEATURES. Identical for every map.
CFG = {
    "grain_deg": 10.0,        # grain boundary threshold (AZtec used 15 on the AR map)
    "min_pixels": 10,         # minimum grain size, reproduces the reported ECD
    "kam_ceiling_deg": 5.0,   # KAM pairs above this are dropped (AZtec setting)
    "tiles_x": 4,             # tile grid across map X
    "tiles_y": 3,             # tile grid across map Y (RD)
}

RAW, PROC = "EBSD/Data", "Data Processing/Data"
KAM_A = "Data Processing/Analyses/KAM1"
GRAIN_A = "Data Processing/Analyses/GrainSizing"
QUALITY = ["Band Contrast", "Band Slope", "Pattern Quality",
           "Mean Angular Deviation", "Bands", "Error"]


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------
def _s(g, k, default=None):
    return np.ravel(g[k][()])[0] if k in g else default


def _text(v):
    return v.decode(errors="replace").strip() if isinstance(v, (bytes, np.bytes_)) else str(v).strip()


def _deg(x):
    x = float(x)
    return float(np.degrees(x)) if abs(x) < 1.6 else x


def _field_deg(a):
    a = np.asarray(a, float).ravel()
    f = a[np.isfinite(a)]
    return np.degrees(a) if f.size and np.nanmax(np.abs(f)) < 1.6 else a


def austenite_id(hdr, phase):
    """Find austenite by NAME ('fcc'), because the phase id differs between
    acquisition campaigns (id 3 on 33 maps, id 1 on 8). Fall back to count."""
    names = {}
    if "Phases" in hdr:
        for pid in hdr["Phases"].keys():
            g = hdr["Phases"][pid]
            if "Phase Name" in g:
                names[int(pid)] = _text(np.ravel(g["Phase Name"][()])[0])
    fcc = [i for i, n in names.items() if "fcc" in n.lower()]
    if len(fcc) == 1:
        return fcc[0], names[fcc[0]], "by-name"
    ids, c = np.unique(phase, return_counts=True)
    m = ids > 0
    i = int(ids[m][np.argmax(c[m])])
    return i, names.get(i, ""), "by-count"


def read_map(path: Path) -> dict:
    import h5py
    with h5py.File(path, "r") as f:
        s = f["1"]
        hdr = s["EBSD/Header"]
        m = {
            "nx": int(_s(hdr, "X Cells")), "ny": int(_s(hdr, "Y Cells")),
            "step_x": float(_s(hdr, "X Step")), "step_y": float(_s(hdr, "Y Step")),
        }
        for br, key in ((RAW, "raw"), (PROC, "proc")):
            m[f"{key}_euler"] = np.asarray(s[f"{br}/Euler"][()], np.float64).reshape(-1, 3)
            m[f"{key}_phase"] = np.asarray(s[f"{br}/Phase"][()]).ravel().astype(np.int16)
        m["quality"], m["quality_src"] = {}, {}
        for q in QUALITY:
            for br, tag in ((RAW, "raw"), (PROC, "proc")):
                if f"{br}/{q}" in s:
                    m["quality"][q] = np.asarray(s[f"{br}/{q}"][()], np.float32).ravel()
                    m["quality_src"][q] = tag
                    break
        m["aztec_kam"] = _field_deg(s[KAM_A + "/Data/Misorientation Angle"][()])
        m["aztec_grain"] = np.asarray(s[GRAIN_A + "/Data/Grain Index"][()]).ravel().astype(np.int64)
        m["file_kam_max"] = _deg(_s(s[KAM_A + "/Header"], "Maximum Angle"))
        m["file_grain_deg"] = _deg(_s(s[GRAIN_A + "/Header"], "Minimum Angle"))
        m["aus_id"], m["aus_name"], m["aus_method"] = austenite_id(hdr, m["proc_phase"])
    n = m["nx"] * m["ny"]
    for k in ("raw_euler", "proc_euler"):
        if len(m[k]) != n:
            raise ValueError(f"{k}: {len(m[k])} orientations but grid is {n}")
    return m


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
def analyse(quats, valid, shape, step, grain_deg, kam_deg, min_px):
    """KAM, grains, GROD, GOS on one orientation field."""
    from ebsd_core import kam, segment_grains, grod_and_gos
    k = kam(quats, shape, valid, ceiling_deg=kam_deg)
    lab = segment_grains(quats, shape, valid, threshold_deg=grain_deg, min_pixels=min_px)
    grod, gos = grod_and_gos(quats, lab)
    cnt = np.bincount(lab[lab >= 0], minlength=int(lab.max() + 1))
    ecd = 2.0 * np.sqrt(cnt * step * step / np.pi)
    big = cnt >= 30
    r_size = float(np.corrcoef(np.log(ecd[big]), gos[big])[0, 1]) if big.sum() > 10 else float("nan")
    return {"kam": k, "lab": lab, "grod": grod, "gos": gos, "cnt": cnt, "ecd": ecd,
            "mean_kam": float(np.nanmean(k[valid])),
            "gos_area": float(np.average(gos, weights=cnt)) if cnt.sum() else float("nan"),
            "gos_count": float(np.nanmean(gos)) if len(gos) else float("nan"),
            "identity": float(np.nanmean(grod)),
            "n_grains": int(len(cnt)), "mean_ecd": float(ecd.mean()) if len(ecd) else float("nan"),
            "r_logecd_gos": r_size}


def gate(m, quats, valid, shape, pre=None):
    """Stage 0 against AZtec's stored per-pixel output, on one orientation branch.
    `pre` reuses an analysis already computed at the file's own settings."""
    from ebsd_core import grod_and_gos
    ny, nx = shape
    n = nx * ny
    a = pre if pre is not None else analyse(quats, valid, shape, m["step_x"], m["file_grain_deg"],
                                            m["file_kam_max"], CFG["min_pixels"])
    az_kam = m["aztec_kam"]
    both = np.isfinite(a["kam"]) & np.isfinite(az_kam) & valid & (az_kam > 0)
    d = a["kam"][both] - az_kam[both]
    g = {
        "kam_points": int(both.sum()),
        "kam_r": float(np.corrcoef(a["kam"][both], az_kam[both])[0, 1]),
        "kam_median_absdiff": float(np.median(np.abs(d))),
        "kam_mean_ours": float(a["kam"][both].mean()),
        "kam_mean_aztec": float(az_kam[both].mean()),
    }
    # grain boundaries: same-grain vs different-grain agreement on neighbour pairs
    lab, azg = a["lab"], m["aztec_grain"]
    idx = np.arange(n).reshape(ny, nx)
    pa = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
    pb = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
    ok = valid[pa] & valid[pb] & (lab[pa] >= 0) & (lab[pb] >= 0) & (azg[pa] > 0) & (azg[pb] > 0)
    g["boundary_pairs"] = int(ok.sum())
    g["boundary_agreement"] = float(((lab[pa][ok] == lab[pb][ok]) ==
                                     (azg[pa][ok] == azg[pb][ok])).mean())
    # GOS on AZtec's own grain labels: isolates the orientation maths
    az = np.where(valid, azg, 0)
    uniq = np.unique(az[az > 0])
    remap = np.full(int(az.max()) + 2, -1, np.int64)
    remap[uniq] = np.arange(len(uniq))
    az_lab = np.where(az > 0, remap[az], -1)
    _, gos_az = grod_and_gos(quats, az_lab)
    cnt_az = np.bincount(az_lab[az_lab >= 0], minlength=len(uniq))
    g.update({
        "gos_area_our_grains": a["gos_area"],
        "gos_area_aztec_grains": float(np.average(gos_az, weights=cnt_az)),
        "identity_grod_mean": a["identity"],
        "n_grains_ours": a["n_grains"], "n_grains_aztec": int(len(uniq)),
        "mean_ecd_um": a["mean_ecd"], "r_logecd_gos": a["r_logecd_gos"],
    })
    g["pass_kam"] = bool(g["kam_r"] > 0.99 and g["kam_median_absdiff"] < 0.05)
    g["pass_boundaries"] = bool(g["boundary_agreement"] > 0.98)
    g["pass_identity"] = bool(abs(a["gos_area"] - a["identity"]) < 1e-6)
    g["pass_all"] = g["pass_kam"] and g["pass_boundaries"] and g["pass_identity"]
    return g, a


# ---------------------------------------------------------------------------
# one map, end to end
# ---------------------------------------------------------------------------
def convert_one(task: dict) -> dict:
    import pyarrow as pa
    import pyarrow.dataset as pds
    from ebsd_core import euler_to_quat

    t0 = time.time()
    sid, out = task["scan_id"], Path(task["out"])
    m = read_map(Path(task["path"]))
    nx, ny, step = m["nx"], m["ny"], m["step_x"]
    shape, n = (ny, nx), nx * ny
    t_read = time.time() - t0

    # ---- 1. features, raw branch (decision D14) --------------------------------
    q_proc = euler_to_quat(m["proc_euler"])
    v_proc = m["proc_phase"] == m["aus_id"]
    v_raw = m["raw_phase"] == m["aus_id"]
    identical = (np.array_equal(m["raw_phase"], m["proc_phase"])
                 and np.array_equal(m["raw_euler"], m["proc_euler"]))
    same_settings = (abs(m["file_grain_deg"] - CFG["grain_deg"]) < 1e-6
                     and abs(m["file_kam_max"] - CFG["kam_ceiling_deg"]) < 1e-6)
    q_raw = q_proc if identical else euler_to_quat(m["raw_euler"])
    a = analyse(q_raw, v_raw, shape, step, CFG["grain_deg"], CFG["kam_ceiling_deg"],
                CFG["min_pixels"])
    t_feat = time.time() - t0 - t_read

    # ---- 2. gate against AZtec's stored per-pixel output ------------------------
    # AZtec's stored KAM/grain analyses are NOT always computed from the processed
    # branch: on the 9 cleaned maps (Session 3) they match the RAW data exactly.
    # So where the branches differ, gate BOTH and keep the one AZtec's own
    # analyses were computed from (higher KAM r). The other is recorded, not hidden.
    g_raw, a_raw_file = gate(m, q_raw, v_raw, shape, pre=a if same_settings else None)
    if identical:
        g, gate_branch, r_other = g_raw, "raw=processed", float("nan")
        a_proc = a_raw_file
    else:
        g_proc, a_proc = gate(m, q_proc, v_proc, shape)
        if g_raw["kam_r"] >= g_proc["kam_r"]:
            g, gate_branch, r_other = g_raw, "raw", g_proc["kam_r"]
        else:
            g, gate_branch, r_other = g_proc, "processed", g_raw["kam_r"]
    route = "features=gate" if (same_settings and gate_branch != "processed") else "separate"
    t_gate = time.time() - t0 - t_read - t_feat

    # ---- 3a. points table -------------------------------------------------------
    idx = np.arange(n)
    ix, iy = (idx % nx).astype(np.int32), (idx // nx).astype(np.int32)
    tile = ((iy * CFG["tiles_y"]) // ny) * CFG["tiles_x"] + (ix * CFG["tiles_x"]) // nx
    unindexed_raw = m["raw_phase"] == 0
    cols = {
        "scan_id": pa.array(np.full(n, sid)),
        "tile_id": pa.array(tile.astype(np.int8)),
        "ix": pa.array(ix.astype(np.int16)), "iy": pa.array(iy.astype(np.int16)),
        "x_um": pa.array((ix * step).astype(np.float32)),
        "y_um": pa.array((iy * m["step_y"]).astype(np.float32)),
        "phase": pa.array(m["raw_phase"].astype(np.int8)),
        "is_austenite": pa.array(v_raw),
        "euler1": pa.array(m["raw_euler"][:, 0].astype(np.float32)),
        "euler2": pa.array(m["raw_euler"][:, 1].astype(np.float32)),
        "euler3": pa.array(m["raw_euler"][:, 2].astype(np.float32)),
        "kam_deg": _f32(a["kam"]),
        "grain_id": pa.array(a["lab"].astype(np.int32)),
        "grod_deg": _f32(a["grod"]),
    }
    for q, arr in m["quality"].items():
        v = arr.astype(np.float32).copy()
        if m["quality_src"][q] == "proc":
            v[unindexed_raw] = np.nan     # processed-only channel: no value where raw is unindexed
        cols[q.lower().replace(" ", "_")] = _f32(v)
    points = pa.table(cols)

    part = pds.partitioning(pa.schema([("scan_id", pa.string()), ("tile_id", pa.int8())]),
                            flavor="hive")
    fmt = pds.ParquetFileFormat()
    pds.write_dataset(points, base_dir=str(out / "points"), format="parquet",
                      partitioning=part, existing_data_behavior="delete_matching",
                      basename_template="part-{i}.parquet",
                      file_options=fmt.make_write_options(compression="snappy"))

    # ---- 3b. grains table -------------------------------------------------------
    lab, cnt = a["lab"], a["cnt"]
    ng = len(cnt)
    keep = lab >= 0
    cx = np.bincount(lab[keep], weights=(ix[keep] * step), minlength=ng) / np.maximum(cnt, 1)
    cy = np.bincount(lab[keep], weights=(iy[keep] * m["step_y"]), minlength=ng) / np.maximum(cnt, 1)
    L = lab.reshape(ny, nx)
    edge = np.zeros(ng, bool)
    e = np.unique(np.concatenate([L[0], L[-1], L[:, 0], L[:, -1]]))
    edge[e[e >= 0]] = True
    gtx = np.minimum((cx / (nx * step) * CFG["tiles_x"]).astype(int), CFG["tiles_x"] - 1)
    gty = np.minimum((cy / (ny * m["step_y"]) * CFG["tiles_y"]).astype(int), CFG["tiles_y"] - 1)
    grains = pa.table({
        "scan_id": pa.array(np.full(ng, sid)),
        "grain_id": pa.array(np.arange(ng, dtype=np.int32)),
        "n_px": pa.array(cnt.astype(np.int32)),
        "area_um2": pa.array((cnt * step * m["step_y"]).astype(np.float32)),
        "ecd_um": pa.array(a["ecd"].astype(np.float32)),
        "gos_deg": _f32(a["gos"]),
        "centroid_x_um": pa.array(cx.astype(np.float32)),
        "centroid_y_um": pa.array(cy.astype(np.float32)),
        "touches_edge": pa.array(edge),
        "grain_tile_id": pa.array((gty * CFG["tiles_x"] + gtx).astype(np.int8)),
    })
    gpart = pds.partitioning(pa.schema([("scan_id", pa.string())]), flavor="hive")
    pds.write_dataset(grains, base_dir=str(out / "grains"), format="parquet",
                      partitioning=gpart, existing_data_behavior="delete_matching",
                      basename_template="part-{i}.parquet",
                      file_options=fmt.make_write_options(compression="snappy"))
    t_write = time.time() - t0 - t_read - t_gate - t_feat

    # ---- 4. manifest --------------------------------------------------------------
    res = {
        "scan_id": sid, "status": "ok", "filename": Path(task["path"]).name,
        "nx": nx, "ny": ny, "step_um": step, "n_points": n,
        "austenite_id": m["aus_id"], "austenite_name": m["aus_name"], "austenite_found": m["aus_method"],
        "file_grain_deg": m["file_grain_deg"], "file_kam_max_deg": m["file_kam_max"],
        "raw_equals_processed": bool(identical), "feature_route": route,
        "gate_branch": gate_branch, "gate_kam_r_other_branch": r_other,
        "pct_austenite_raw": round(100 * v_raw.mean(), 3),
        "pct_austenite_proc": round(100 * v_proc.mean(), 3),
        "pct_unindexed_raw": round(100 * unindexed_raw.mean(), 3),
        **{f"gate_{k}": v for k, v in g.items()},
        "feat_mean_kam_deg": a["mean_kam"], "feat_gos_area_deg": a["gos_area"],
        "feat_gos_count_deg": a["gos_count"], "feat_n_grains": a["n_grains"],
        "feat_mean_ecd_um": a["mean_ecd"], "feat_r_logecd_gos": a["r_logecd_gos"],
        # raw minus processed at IDENTICAL settings: what AZtec cleanup changed.
        # Zero where raw == processed; NaN if settings also differ (not separable).
        "cleanup_delta_mean_kam": (0.0 if identical else
                                   (a["mean_kam"] - a_proc["mean_kam"]) if same_settings else float("nan")),
        "cleanup_delta_gos_area": (0.0 if identical else
                                   (a["gos_area"] - a_proc["gos_area"]) if same_settings else float("nan")),
        # our fixed 10 deg convention minus the file's own grain threshold, same data.
        # Non-zero only where AZtec used a different threshold (the as-received map).
        "threshold_delta_gos_area": ((a["gos_area"] - a_raw_file["gos_area"])
                                     if not same_settings else 0.0),
        "threshold_delta_mean_ecd": ((a["mean_ecd"] - a_raw_file["mean_ecd"])
                                     if not same_settings else 0.0),
        "quality_sources": json.dumps(m["quality_src"]),
        "settings": json.dumps(CFG),
        "t_read_s": round(t_read, 2), "t_gate_s": round(t_gate, 2),
        "t_features_s": round(t_feat, 2), "t_write_s": round(t_write, 2),
        "t_total_s": round(time.time() - t0, 2),
        "worker_pid": os.getpid(), "finished": datetime.now().isoformat(timespec="seconds"),
    }
    (out / "manifest").mkdir(parents=True, exist_ok=True)
    tmp = out / "manifest" / f".{sid}.json.tmp"
    tmp.write_text(json.dumps(res, indent=1, default=float))
    tmp.replace(out / "manifest" / f"{sid}.json")
    return res


def _f32(v):
    """float32 column with undefined values stored as NULL, not NaN.
    Spark treats NaN as a number (avg of anything with a NaN is NaN) but skips
    NULL, so undefined KAM/GROD must be NULL or every Spark mean breaks."""
    import pyarrow as pa
    v = np.asarray(v, np.float32)
    return pa.array(v, mask=~np.isfinite(v))


def safe_convert(task: dict) -> dict:
    try:
        return convert_one(task)
    except Exception as e:
        return {"scan_id": task["scan_id"], "status": "error",
                "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}


# ---------------------------------------------------------------------------
# engines
# ---------------------------------------------------------------------------
def run_local(tasks):
    out = []
    t_job = time.time()
    for i, t in enumerate(tasks, 1):
        r = safe_convert(t)
        out.append(r)
        _progress(i, len(tasks), r)
    return out, time.time() - t_job


def _spark_task(task):
    import phase1_convert as pc          # shipped to workers with addPyFile
    return pc.safe_convert(task)


def run_spark(tasks, workers):
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master(f"local[{workers}]").appName("phase1-convert")
             .config("spark.driver.memory", "2g")
             .config("spark.python.worker.reuse", "true")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    sc = spark.sparkContext
    sc.setLogLevel("ERROR")
    here = Path(__file__).resolve().parent
    sc.addPyFile(str(here / "ebsd_core.py"))
    sc.addPyFile(str(Path(__file__).resolve()))
    print(f"Spark {spark.version}, master local[{workers}], "
          f"{len(tasks)} tasks in {len(tasks)} partitions (one file each)")
    t_job = time.time()
    out = sc.parallelize(tasks, len(tasks)).map(_spark_task).collect()
    t_job = time.time() - t_job
    spark.stop()
    for i, r in enumerate(out, 1):
        _progress(i, len(out), r)
    return out, t_job


def _progress(i, n, r):
    if r["status"] == "ok":
        print(f"  [{i:>2}/{n}] {r['scan_id']:<13} gate {'PASS' if r['gate_pass_all'] else 'CHECK'}"
              f"  KAM r {r['gate_kam_r']:.6f}  bnd {100*r['gate_boundary_agreement']:.2f}%"
              f"  gate on {r['gate_branch']:<13} {r['t_total_s']:>6.1f} s")
    else:
        print(f"  [{i:>2}/{n}] {r['scan_id']:<13} ERROR {r['error']}")


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5dir", required=True)
    ap.add_argument("--inventory", required=True, help="inventory.csv from Step 1")
    ap.add_argument("--out", required=True, help="root folder of the Parquet store")
    ap.add_argument("--engine", choices=["local", "spark"], default="local")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--only", nargs="*", help="scan_ids to convert (default: all)")
    ap.add_argument("--force", action="store_true", help="redo maps already converted")
    a = ap.parse_args()

    import pandas as pd
    inv = pd.read_csv(a.inventory)
    inv = inv[inv["error"].isna()] if "error" in inv else inv
    files = {p.name: p for p in Path(a.h5dir).rglob("*.h5oina")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tasks = []
    for _, r in inv.iterrows():
        sid = str(r["scan_id"])
        if a.only and sid not in a.only:
            continue
        if r["filename"] not in files:
            print(f"  missing file for {sid}: {r['filename']}")
            continue
        if not a.force and (out / "manifest" / f"{sid}.json").exists():
            continue
        tasks.append({"scan_id": sid, "path": str(files[r["filename"]]), "out": str(out),
                      "n_points": int(r["n_points"])})
    tasks.sort(key=lambda t: -t["n_points"])       # big maps first balances the workers
    if a.only:
        unknown = set(a.only) - set(inv["scan_id"].astype(str))
        if unknown:
            print(f"  not in inventory: {sorted(unknown)}")
    print(f"{len(tasks)} map(s) to convert with engine={a.engine}"
          + (f", workers={a.workers}" if a.engine == "spark" else ""))

    if tasks:
        t0 = time.time()
        res, job = run_spark(tasks, a.workers) if a.engine == "spark" else run_local(tasks)
        wall = time.time() - t0
        ok = [r for r in res if r["status"] == "ok"]
        busy = sum(r["t_total_s"] for r in ok)
        print(f"\nwall-clock {wall:.1f} s total, of which job {job:.1f} s "
              f"(engine start-up {wall - job:.1f} s); {len(ok)} map(s)")
        print(f"sum of per-map times {busy:.1f} s; concurrency during job {busy/job:.2f} "
              "(tasks running at once -- NOT speed-up)")
        log = out / "runs.csv"
        speedup = float("nan")
        if log.exists():
            prev = pd.read_csv(log)
            base = prev[(prev["engine"] == "local") & (prev["n_maps"] == len(ok))]
            if len(base):
                speedup = float(base["wall_s"].iloc[-1]) / wall
                print(f"speed-up vs last local run on {len(ok)} maps: {speedup:.2f}x "
                      f"(local {base['wall_s'].iloc[-1]:.0f} s / this run {wall:.0f} s)")
        row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "engine": a.engine,
               "workers": a.workers if a.engine == "spark" else 1, "n_maps": len(ok),
               "n_errors": len(res) - len(ok), "wall_s": round(wall, 1), "job_s": round(job, 1),
               "startup_s": round(wall - job, 1), "sum_task_s": round(busy, 1),
               "concurrency": round(busy / job, 2), "speedup_vs_local": round(speedup, 2),
               "threads_env": os.environ.get("OMP_NUM_THREADS", "unset")}
        prev = pd.read_csv(log) if log.exists() else pd.DataFrame()
        if "parallelism" in prev:                  # older log format: same quantity, old name
            prev = prev.rename(columns={"parallelism": "concurrency"})
        pd.concat([prev, pd.DataFrame([row])], ignore_index=True).to_csv(log, index=False)
        for r in res:
            if r["status"] != "ok":
                print(f"\n--- {r['scan_id']} failed ---\n{r['trace']}")

    # validation table from every manifest present (this run and earlier ones)
    rows = [json.loads(p.read_text()) for p in sorted((out / "manifest").glob("*.json"))]
    if not rows:
        return
    vt = pd.DataFrame(rows)
    vt.to_csv(out / "validation_table.csv", index=False)
    show = ["scan_id", "step_um", "pct_austenite_raw", "gate_kam_r", "gate_kam_median_absdiff",
            "gate_boundary_agreement", "gate_gos_area_our_grains", "gate_gos_area_aztec_grains",
            "gate_r_logecd_gos", "gate_pass_all", "gate_branch",
            "cleanup_delta_mean_kam", "cleanup_delta_gos_area", "threshold_delta_gos_area"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 100)
    print(f"  VALIDATION TABLE  ({len(vt)} maps)   -> {out/'validation_table.csv'}")
    print("=" * 100)
    print(vt[show].sort_values("scan_id").to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\ngate PASS on {int(vt['gate_pass_all'].sum())}/{len(vt)} maps"
          f"   r(log ECD, GOS): min {vt['gate_r_logecd_gos'].min():+.3f}"
          f"  median {vt['gate_r_logecd_gos'].median():+.3f}")
    cl = vt[~vt["raw_equals_processed"]]
    if len(cl):
        print(f"cleaned maps ({len(cl)}): raw minus processed  "
              f"mean KAM {cl['cleanup_delta_mean_kam'].mean():+.4f} deg,  "
              f"GOS {cl['cleanup_delta_gos_area'].mean():+.4f} deg (averages)")
    print(f"total points in store: {int(vt['n_points'].sum()):,}")


if __name__ == "__main__":
    main()
