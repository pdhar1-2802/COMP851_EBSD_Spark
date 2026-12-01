#!/usr/bin/env python3
# =============================================================================
#  phase1_inventory.py  --  COMP 851, Phase 1, Step 1
#
#  WHAT THIS DOES
#  --------------
#  Opens every .h5oina file in a folder and reads ONLY its headers and two
#  small integer arrays (phase ids). No orientation maths is done. Each file
#  becomes one row of inventory.csv. Runs in seconds per file.
#
#  WHY IT EXISTS
#  -------------
#  Step 2 converts all 41 files to Parquet and treats them identically. That
#  is only safe if the files really ARE alike. This script checks that first,
#  and answers five questions the handoff left open:
#
#    1. Which condition is each file?      (filename parsing, duplicates, gaps)
#    2. What is each map's step size?      (closes the 400/600 C records gap)
#    3. Did AZtec use the same KAM and grain settings on every map?
#       If not, the master-database values are not comparable across maps.
#    4. Is the dominant phase the same phase, with the same name, everywhere?
#    5. Is every dataset that Step 2 and the Stage 0 gate need present?
#
#  It also lists every header field whose value differs between files, so
#  acquisition differences (tilt, voltage, specimen orientation ...) surface
#  automatically instead of being discovered later as unexplained scatter.
#
#  OUTPUTS  (in --out, default ./phase1_out)
#    inventory.csv          one row per file
#    header_values_long.csv every scalar header field, every file (long form)
#    header_variation.csv   header fields whose value is not the same everywhere
#
#  USAGE
#    python phase1_inventory.py "/content/drive/MyDrive/EBSD_H5OINA"
#    python phase1_inventory.py FOLDER --names name_overrides.csv
#
#  name_overrides.csv (optional) has two columns, filename,scan_id -- use it
#  for any file the parser cannot name (e.g. the as-received map).
# =============================================================================

from __future__ import annotations

import argparse
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# The designed matrix. Used only to report which conditions are MISSING.
# ---------------------------------------------------------------------------
SCHEDULES = ["3-3", "4-2"]
TEMPS_C = [400, 600, 800, 1000, 1200]
REDUCTIONS = [10, 20, 30, 40]
EXPECTED = {f"{s}_{r}_{t}" for s in SCHEDULES for t in TEMPS_C for r in REDUCTIONS}
AS_RECEIVED_ID = "AR"

# ---------------------------------------------------------------------------
# Where things live inside an H5OINA slice (confirmed in Stage 0).
# ---------------------------------------------------------------------------
PROC = "Data Processing/Data"
RAW = "EBSD/Data"
ANALYSES = "Data Processing/Analyses"
QUALITY_FIELDS = ["Band Contrast", "Band Slope", "Mean Angular Deviation",
                  "Bands", "Error", "Pattern Quality"]

# Filename pattern, e.g. "... B1000C_4_2_30 Specimen 1 ..." -> 4-2_30_1000
# Real names seen: "B1000C_4_2_30", "B800_3_3_10", "A400_3_3_10" -> plate letter
# and the trailing C are both optional. The look-behind stops "SS316L" matching.
NAME_RE = re.compile(r"(?<![A-Za-z0-9])[AB]?(\d{3,4})C?[\s_-]+(\d)[\s_-]+(\d)[\s_-]+(\d{1,2})(?!\d)",
                     re.IGNORECASE)
AR_RE = re.compile(r"as[\s_-]*received", re.IGNORECASE)
CLEAN_RE = re.compile(r"(mild[\s_-]*cleaned|cleaned)", re.IGNORECASE)
MAPNO_RE = re.compile(r"Map\s*Data\s*(\d+)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _text(v) -> str:
    if isinstance(v, (bytes, np.bytes_)):
        return v.decode(errors="replace").strip()
    return str(v).strip()


def _scalar(ds):
    """Read a small header dataset as a number or string; None for real arrays."""
    v = ds[()]
    if isinstance(v, np.ndarray):
        if v.size == 0 or v.size > 3:
            return None                      # arrays are data, not settings
        vals = [_text(x) if isinstance(x, (bytes, np.bytes_, str)) else float(x)
                for x in v.ravel()]
        if len(vals) == 1:
            return vals[0]
        return ";".join(f"{x:g}" if isinstance(x, float) else x for x in vals)
    if isinstance(v, (bytes, np.bytes_, str)):
        return _text(v)
    return float(v)


def _to_deg(x):
    """H5OINA stores angles in radians. Settings below ~1.6 are radians."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(float(np.degrees(x)), 4) if abs(x) < 1.6 else round(x, 4)


def _sid(v) -> str:
    """scan_id for printing; unnamed maps show as UNNAMED instead of nan/None."""
    return "UNNAMED" if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v) else str(v)


def parse_condition(fname: str) -> tuple[str | None, str]:
    """Return (scan_id, status). status: ok | unexpected | unparsed."""
    if AR_RE.search(fname):
        return AS_RECEIVED_ID, "auto-AR"
    m = NAME_RE.search(fname)
    if not m:
        return None, "unparsed"
    temp, a, b, red = int(m.group(1)), m.group(2), m.group(3), int(m.group(4))
    sid = f"{a}-{b}_{red}_{temp}"
    return sid, ("ok" if sid in EXPECTED else "unexpected")


def find_quality(s) -> dict:
    """Where each pattern-quality channel lives: 'proc', 'raw' or 'missing'."""
    out = {}
    for q in QUALITY_FIELDS:
        if f"{PROC}/{q}" in s:
            out[q] = "proc"
        elif f"{RAW}/{q}" in s:
            out[q] = "raw"
        else:
            out[q] = "missing"
    return out


# ---------------------------------------------------------------------------
# one file
# ---------------------------------------------------------------------------
def inspect_file(path: Path, overrides: dict) -> tuple[dict, list[dict]]:
    import h5py

    t0 = time.time()
    row: dict = {"filename": path.name, "size_mb": round(path.stat().st_size / 1e6, 1)}
    headers: list[dict] = []

    if path.name in overrides:
        row["scan_id"], row["name_status"] = overrides[path.name], "override"
    else:
        row["scan_id"], row["name_status"] = parse_condition(path.name)
    m = MAPNO_RE.search(path.name)
    row["map_number"] = int(m.group(1)) if m else None
    c = CLEAN_RE.search(path.name)
    row["cleaning_tag"] = c.group(1).lower().replace(" ", "-").replace("_", "-") if c else ""

    with h5py.File(path, "r") as f:
        slices = sorted(k for k in f.keys() if k.isdigit())
        row["slices"] = ";".join(slices)
        if not slices:
            raise RuntimeError("no numbered slice group in file")
        s = f[slices[0]]

        # --- grid and step (question 2) -----------------------------------
        hdr = s["EBSD/Header"]
        row["nx"] = int(np.ravel(hdr["X Cells"][()])[0])
        row["ny"] = int(np.ravel(hdr["Y Cells"][()])[0])
        row["step_x_um"] = round(float(np.ravel(hdr["X Step"][()])[0]), 4)
        row["step_y_um"] = round(float(np.ravel(hdr["Y Step"][()])[0]), 4)
        row["n_grid"] = row["nx"] * row["ny"]
        row["field_x_um"] = round(row["nx"] * row["step_x_um"], 1)
        row["field_y_um"] = round(row["ny"] * row["step_y_um"], 1)

        # every scalar header field, for the variation report
        for k in hdr.keys():
            obj = hdr[k]
            if hasattr(obj, "shape"):                       # a dataset
                try:
                    v = _scalar(obj)
                except Exception:
                    v = None
                if v is not None:
                    headers.append({"filename": path.name, "key": k, "value": _text(v)
                                    if not isinstance(v, (int, float, np.number)) else v})

        # phase names, if stored (question 4)
        names = {}
        if "Phases" in hdr:
            for pid in hdr["Phases"].keys():
                g = hdr["Phases"][pid]
                if "Phase Name" in g:
                    names[int(pid)] = _text(np.ravel(g["Phase Name"][()])[0])

        # --- which branch holds Phase / Euler (question 5) ------------------
        row["has_proc_euler"] = f"{PROC}/Euler" in s
        row["has_raw_euler"] = f"{RAW}/Euler" in s
        pbranch = PROC if f"{PROC}/Phase" in s else (RAW if f"{RAW}/Phase" in s else None)
        row["phase_branch"] = {PROC: "proc", RAW: "raw", None: "missing"}[pbranch]

        if pbranch:
            phase = np.asarray(s[f"{pbranch}/Phase"][()]).ravel()
            row["n_points"] = int(phase.size)
            row["points_match_grid"] = phase.size == row["n_grid"]
            ids, cnt = np.unique(phase, return_counts=True)
            frac = {int(i): c / phase.size for i, c in zip(ids, cnt)}
            row["phase_fractions"] = ";".join(f"{i}:{100*v:.2f}%" for i, v in frac.items())
            row["phase_names"] = ";".join(f"{i}:{n}" for i, n in sorted(names.items()))
            indexed = {i: v for i, v in frac.items() if i > 0}
            dom = max(indexed, key=indexed.get) if indexed else None
            row["dominant_phase_id"] = dom
            row["dominant_phase_name"] = names.get(dom, "")
            row["pct_dominant"] = round(100 * indexed.get(dom, 0), 2)
            row["pct_unindexed"] = round(100 * frac.get(0, 0), 2)
            row["pct_other_phases"] = round(100 - row["pct_dominant"] - row["pct_unindexed"], 2)
            row["n_valid_points"] = int(round(indexed.get(dom, 0) * phase.size))

        # --- cleanup footprint: what did processing change? ----------------
        # Measured from the file itself, so it does not depend on filename tags.
        if f"{RAW}/Phase" in s and f"{PROC}/Phase" in s:
            p_raw = np.asarray(s[f"{RAW}/Phase"][()]).ravel()
            p_pro = np.asarray(s[f"{PROC}/Phase"][()]).ravel()
            if p_raw.size == p_pro.size:
                n = p_raw.size
                row["raw_pct_unindexed"] = round(100 * (p_raw == 0).mean(), 2)
                row["cleanup_pct_filled"] = round(100 * ((p_raw == 0) & (p_pro > 0)).mean(), 2)
                row["cleanup_pct_phase_changed"] = round(
                    100 * ((p_raw > 0) & (p_pro > 0) & (p_raw != p_pro)).mean(), 2)
                if f"{RAW}/Euler" in s and f"{PROC}/Euler" in s:
                    e_raw = np.asarray(s[f"{RAW}/Euler"][()], np.float32)
                    e_pro = np.asarray(s[f"{PROC}/Euler"][()], np.float32)
                    both = (p_raw > 0) & (p_pro > 0)
                    # Compare by misorientation under cubic symmetry, so an angle
                    # stored in a different range or symmetry variant does not
                    # count as a change. Falls back to raw angles without ebsd_core.
                    try:
                        from ebsd_core import euler_to_quat, disorientation_angle
                        ang = np.zeros(n)
                        ang[both] = disorientation_angle(euler_to_quat(e_raw[both]),
                                                         euler_to_quat(e_pro[both]))
                        moved = both & (ang > 0.1)
                        row["reorient_method"] = "misorientation>0.1deg"
                    except ImportError:
                        moved = both & (np.abs(e_raw - e_pro).max(axis=1) > 1e-4)
                        row["reorient_method"] = "raw-euler-diff"
                    row["cleanup_pct_reoriented"] = round(100 * moved.mean(), 2)
                row["cleanup_pct_total"] = round(
                    row["cleanup_pct_filled"] + row["cleanup_pct_phase_changed"]
                    + row.get("cleanup_pct_reoriented", 0), 2)

        for q, where in find_quality(s).items():
            row[f"q_{q.lower().replace(' ', '_')}"] = where

        # --- AZtec analysis settings (question 3) ---------------------------
        dp = s["Data Processing"] if "Data Processing" in s else None
        row["data_processing_groups"] = ";".join(sorted(dp.keys())) if dp is not None else ""
        an = s[ANALYSES] if ANALYSES in s else None
        groups = sorted(an.keys()) if an is not None else []
        row["analyses_present"] = ";".join(groups)
        kam_g = [g for g in groups if g.upper().startswith("KAM")]
        grn_g = [g for g in groups if g.lower().startswith("grainsizing")]
        row["kam_group"] = kam_g[0] if kam_g else ""
        row["grain_group"] = grn_g[0] if grn_g else ""
        row["multiple_kam_groups"] = len(kam_g) > 1

        if kam_g:
            kh = an[kam_g[0]].get("Header", {})
            get = lambda k: _scalar(kh[k]) if k in kh else None
            row["kam_kernel_shape"] = get("Kernel Shape")
            row["kam_kernel_size"] = get("Kernel Size")
            row["kam_only_periphery"] = get("Only Periphery")
            row["kam_max_angle_deg"] = _to_deg(get("Maximum Angle"))
            row["has_aztec_kam_pixels"] = f"{kam_g[0]}/Data/Misorientation Angle" in an
        else:
            row["has_aztec_kam_pixels"] = False

        if grn_g:
            gh = an[grn_g[0]].get("Header", {})
            get = lambda k: _scalar(gh[k]) if k in gh else None
            row["grain_min_angle_deg"] = _to_deg(get("Minimum Angle"))
            row["grain_close_boundaries"] = get("Close Boundaries")
            row["has_aztec_grain_pixels"] = f"{grn_g[0]}/Data/Grain Index" in an
        else:
            row["has_aztec_grain_pixels"] = False

    row["read_seconds"] = round(time.time() - t0, 2)
    return row, headers


# ---------------------------------------------------------------------------
# the archive
# ---------------------------------------------------------------------------
def summarise(inv: pd.DataFrame, hdr_long: pd.DataFrame, out: Path) -> None:
    ok = inv[inv["error"].isna()] if "error" in inv else inv
    line = "=" * 74
    print(f"\n{line}\n  ARCHIVE INVENTORY\n{line}")
    print(f"files found {len(inv)}   read OK {len(ok)}   "
          f"failed {len(inv) - len(ok)}")

    blockers, warnings = [], []

    # 1. naming ------------------------------------------------------------
    print("\n[1] CONDITION NAMES")
    print("    " + ", ".join(f"{k}: {v}" for k, v in
                             Counter(inv["name_status"]).items()))
    unp = inv[inv["scan_id"].isna()]
    for fn in unp["filename"]:
        print(f"    UNNAMED  {fn}")
    if len(unp):
        blockers.append(f"{len(unp)} file(s) have no scan_id -> add them to name_overrides.csv")
    dup = inv.dropna(subset=["scan_id"]).groupby("scan_id")["filename"].apply(list)
    dup = dup[dup.apply(len) > 1]
    for sid, fns in dup.items():
        print(f"    DUPLICATE {sid}:")
        for fn in fns:
            print(f"        {fn}")
    if len(dup):
        blockers.append(f"{len(dup)} condition(s) have more than one file -> choose one each")
    missing = sorted(EXPECTED - set(inv["scan_id"].dropna()))
    print(f"    designed conditions present {len(EXPECTED) - len(missing)}/{len(EXPECTED)}"
          f"   as-received present: {AS_RECEIVED_ID in set(inv['scan_id'])}")
    if missing:
        print("    MISSING  " + ", ".join(missing))
        warnings.append(f"{len(missing)} designed condition(s) have no file")

    # 2. step size -----------------------------------------------------------
    print("\n[2] STEP SIZE (um) BY TEMPERATURE")
    if len(ok):
        t = ok.copy()
        t["temp"] = (t["scan_id"].astype("string").str.extract(r"_(\d+)$")[0]
                     .fillna(t["scan_id"].astype("string")).fillna("unnamed"))
        t["step"] = t["step_x_um"].astype(str) + (
            np.where(t["step_x_um"] != t["step_y_um"], " (non-square!)", ""))
        txt = pd.crosstab(t["temp"], t["step"], margins=True).to_string()
        print("\n".join("    " + ln for ln in txt.splitlines()))
        if (ok["step_x_um"] != ok["step_y_um"]).any():
            blockers.append("non-square step on some map(s)")
        if ok["step_x_um"].nunique() > 1:
            print("    maps not at 3.0 um:")
            for _, r in ok[ok["step_x_um"] != 3.0].sort_values("scan_id").iterrows():
                print(f"        {_sid(r['scan_id']):<14} {r['step_x_um']} um  "
                      f"({int(r['nx'])} x {int(r['ny'])} = {int(r['n_grid']):,} pts)")

    # 2b. re-cleaned files -----------------------------------------------------
    if "cleaning_tag" in ok:
        cl = ok[ok["cleaning_tag"] != ""]
        print(f"\n[2b] FILES MARKED AS RE-CLEANED IN THE FILENAME: {len(cl)}")
        for _, r in cl.sort_values("scan_id").iterrows():
            print(f"    {_sid(r['scan_id']):<14} {r['cleaning_tag']:<14} "
                  f"{r['pct_dominant']:.2f}% dom.  {r['pct_unindexed']:.2f}% unindexed")
        if len(cl):
            warnings.append(f"{len(cl)} file(s) carry a different cleanup level -> "
                            "KAM/GOS may not be comparable to the other maps")
        if "cleanup_pct_total" in ok:
            print("\n[2c] CLEANUP FOOTPRINT (raw branch vs processed branch, % of all points)")
            print(f"    {'scan_id':<14}{'tag':<14}{'raw unidx':>10}{'filled':>9}"
                  f"{'phase chg':>11}{'reoriented':>12}{'TOTAL':>8}")
            for _, r in ok.sort_values("cleanup_pct_total", ascending=False).iterrows():
                print(f"    {_sid(r['scan_id']):<14}{(r['cleaning_tag'] or '-'):<14}"
                      f"{r['raw_pct_unindexed']:>10.2f}{r['cleanup_pct_filled']:>9.2f}"
                      f"{r['cleanup_pct_phase_changed']:>11.2f}"
                      f"{r.get('cleanup_pct_reoriented', float('nan')):>12.2f}"
                      f"{r['cleanup_pct_total']:>8.2f}")
            tagged = ok["cleaning_tag"] != ""
            if tagged.any() and (~tagged).any():
                print(f"    median TOTAL  tagged {ok.loc[tagged,'cleanup_pct_total'].median():.2f}%"
                      f"   untagged {ok.loc[~tagged,'cleanup_pct_total'].median():.2f}%")
            none = ok[ok["cleanup_pct_total"] == 0]
            if len(none):
                print(f"    maps with NO cleanup at all: {len(none)}")
        if "data_processing_groups" in ok:
            vc = ok["data_processing_groups"].value_counts()
            print("    'Data Processing' contents: " + " | ".join(f"{k} (x{v})" for k, v in vc.items()))

    # 3. AZtec settings ------------------------------------------------------
    print("\n[3] AZTEC ANALYSIS SETTINGS -- must be identical on every map")
    for c in ["kam_kernel_shape", "kam_kernel_size", "kam_only_periphery",
              "kam_max_angle_deg", "grain_min_angle_deg", "grain_close_boundaries"]:
        if c in ok:
            vc = ok[c].astype(object).where(ok[c].notna(), "absent").astype(str).value_counts()
            flag = "" if len(vc) == 1 else "   <-- DIFFERS"
            print(f"    {c:<24} " + ", ".join(f"{k} (x{v})" for k, v in vc.items()) + flag)
            if len(vc) > 1:
                blockers.append(f"AZtec setting '{c}' differs between maps")

    # 4. phase ---------------------------------------------------------------
    print("\n[4] DOMINANT PHASE")
    if "dominant_phase_id" in ok:
        vc = ("id " + ok["dominant_phase_id"].astype("Int64").astype(str) + " " +
              ok["dominant_phase_name"].fillna("")).value_counts()
        for k, v in vc.items():
            print(f"    {k} (x{v})")
        if len(vc) > 1:
            blockers.append("dominant phase id/name is not the same on every map")
        print(f"    dominant-phase share: min {ok['pct_dominant'].min():.2f}%  "
              f"median {ok['pct_dominant'].median():.2f}%  max {ok['pct_dominant'].max():.2f}%")
        print(f"    unindexed:            min {ok['pct_unindexed'].min():.2f}%  "
              f"median {ok['pct_unindexed'].median():.2f}%  max {ok['pct_unindexed'].max():.2f}%")
        low = ok[ok["pct_dominant"] < 90]
        for _, r in low.iterrows():
            print(f"    LOW INDEXING  {_sid(r['scan_id']):<14} {r['pct_dominant']:.2f}% austenite  "
                  f"{r['pct_unindexed']:.2f}% unindexed  {r['pct_other_phases']:.2f}% other phases")
        if len(low):
            warnings.append(f"{len(low)} map(s) below 90% dominant-phase indexing")

    # 5. datasets ------------------------------------------------------------
    print("\n[5] DATASETS NEEDED BY STEP 2 AND THE GATE")
    need = {"has_proc_euler": "processed Euler", "has_aztec_kam_pixels": "AZtec KAM per pixel",
            "has_aztec_grain_pixels": "AZtec Grain Index per pixel",
            "points_match_grid": "point count = nx*ny"}
    for c, label in need.items():
        if c in ok:
            bad = ok[~ok[c].fillna(False).astype(bool)]
            print(f"    {label:<30} present on {len(ok) - len(bad)}/{len(ok)}")
            for _, r in bad.iterrows():
                print(f"        MISSING on {r['scan_id']}  ({r['filename']})")
            if len(bad) and c in ("has_proc_euler", "points_match_grid"):
                blockers.append(f"{label} missing on {len(bad)} map(s)")
            elif len(bad):
                warnings.append(f"{label} missing on {len(bad)} map(s) -> gate cannot run there")
    qcols = [c for c in ok.columns if c.startswith("q_")]
    for c in qcols:
        vc = ok[c].value_counts()
        print(f"    {c[2:]:<30} " + ", ".join(f"{k} (x{v})" for k, v in vc.items()))

    # header variation ---------------------------------------------------------
    var = pd.DataFrame()
    if len(hdr_long):
        g = hdr_long.groupby("key")["value"]
        var = pd.DataFrame({"n_files": g.size(), "n_distinct": g.nunique(),
                            "values": g.apply(lambda v: " | ".join(
                                f"{k} (x{n})" for k, n in Counter(map(str, v)).most_common(6)))})
        var = var[var["n_distinct"] > 1].sort_values("n_distinct")
        var.to_csv(out / "header_variation.csv")
        print(f"\n[+] HEADER FIELDS THAT DIFFER BETWEEN FILES: {len(var)} "
              f"(full list in header_variation.csv)")
        for k, r in var.head(25).iterrows():
            print(f"    {k:<32} {r['n_distinct']:>3} values   {r['values'][:70]}")

    # verdict ------------------------------------------------------------------
    print(f"\n{line}")
    if blockers:
        print("  NOT READY for Step 2. Resolve first:")
        for b in blockers:
            print(f"    - {b}")
    else:
        print("  READY for Step 2 (Parquet conversion).")
    for w in warnings:
        print(f"  note: {w}")
    print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder")
    ap.add_argument("--out", default="phase1_out")
    ap.add_argument("--names", help="CSV with columns filename,scan_id")
    a = ap.parse_args()

    folder, out = Path(a.folder), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    overrides = {}
    if a.names:
        o = pd.read_csv(a.names)
        overrides = dict(zip(o["filename"].str.strip(), o["scan_id"].str.strip()))

    files = sorted(folder.rglob("*.h5oina"))
    if not files:
        raise SystemExit(f"no .h5oina files under {folder}")
    print(f"{len(files)} .h5oina file(s) under {folder}\n")

    rows, hdrs = [], []
    for i, p in enumerate(files, 1):
        try:
            r, h = inspect_file(p, overrides)
            r["error"] = None
            hdrs += h
            print(f"  [{i:>2}/{len(files)}] {_sid(r['scan_id']):<14} "
                  f"{r['step_x_um']} um  {r['nx']}x{r['ny']}  "
                  f"{r.get('pct_dominant', float('nan')):.2f}% dom.  "
                  f"{r['read_seconds']} s")
        except Exception as e:                                   # keep going
            r = {"filename": p.name, "error": f"{type(e).__name__}: {e}"}
            r["scan_id"], r["name_status"] = parse_condition(p.name)
            print(f"  [{i:>2}/{len(files)}] FAILED {p.name}: {r['error']}")
        rows.append(r)

    inv = pd.DataFrame(rows)
    first = ["scan_id", "name_status", "filename", "map_number", "step_x_um", "step_y_um",
             "nx", "ny", "n_points", "n_valid_points", "pct_dominant", "pct_unindexed"]
    inv = inv[[c for c in first if c in inv] + [c for c in inv if c not in first]]
    inv.sort_values("scan_id", na_position="first").to_csv(out / "inventory.csv", index=False)
    hdr_long = pd.DataFrame(hdrs)
    hdr_long.to_csv(out / "header_values_long.csv", index=False)

    summarise(inv, hdr_long, out)
    if "n_points" in inv:
        print(f"\ntotal points {int(inv['n_points'].sum()):,}   "
              f"valid (dominant phase) {int(inv['n_valid_points'].sum()):,}")
    print(f"written: {out/'inventory.csv'}, {out/'header_values_long.csv'}, "
          f"{out/'header_variation.csv'}")


if __name__ == "__main__":
    main()
