#!/usr/bin/env python3
# =============================================================================
#  step3_figures.py  --  COMP 851, figures from the Step 3 outputs
#
#  Reads the CSVs written by step3_queries.py (and validation_table.csv) and
#  draws five figures, numbered to follow fig1/fig2 of the report:
#
#    fig3_pruning.png        what each query reads, and how long it takes
#    fig4_shuffle.png        rows at each stage of GOS-from-pixels (partial aggregation)
#    fig5_quantiles.png      approxQuantile: rank error vs guarantee, value error
#    fig6_unresolved.png     unresolved fraction per map: split, tile range, cleaned maps
#    fig7_unresolved_vs_deformation.png   map-level unresolved % vs mean KAM and GOS
#    fig9_conditions.png     (if --step4 given) GOS vs nominal reduction per temperature, from the Step 4 join
#    fig10_f3.png            (only if Part F3 has run) within-grain and grain-level tests per map
#    fig8_f2_rings.png       (only if Part F has run) GROD/KAM next to unresolved
#                            points relative to ordinary grain boundaries, per map
#
#  USAGE
#    python step3_figures.py --step3 STEP3_OUT --validation STORE/validation_table.csv
# =============================================================================
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

NAVY, LIGHT, ORANGE, RED, GREY = "#1F3864", "#8FA3C5", "#C55A11", "#B00020", "#7F7F7F"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})

# Part C shuffle counts. Not written to a CSV by step3_queries.py v1.0, so taken
# from the 41-map console output of 24 Sep 2026 (Part C block).
SHUFFLE = {"rows_read": 20_613_395, "null_grod": 2_568_600,
           "rows_shuffled": 142_587, "grains": 135_453, "join_shuffled": 278_040}


def fig3_pruning(d, out):
    b = pd.read_csv(d / "b_pruning.csv")
    labels = ["Full scan\n18 columns\n41 maps", "1 column\n41 maps", "1 column\n1 map", "1 column\n1 tile"]
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.9))
    x = np.arange(4)
    mib = b.column_mib_needed_footers.to_numpy()
    ax[0].bar(x, mib, color=[LIGHT, NAVY, NAVY, NAVY], width=0.6)
    for i, v in enumerate(mib):
        frac = v / mib[0]
        ax[0].text(i, v * 1.25, f"{v:.3g} MiB" + ("" if i == 0 else f"\n({100*frac:.2g}%)"),
                   ha="center", va="bottom", fontsize=7.5)
    ax[0].set_yscale("log"); ax[0].set_ylim(0.1, 5000)
    ax[0].set_xticks(x, labels, fontsize=7.5); ax[0].set_ylabel("Column data read (MiB, log)")
    ax[0].set_title("Data read: column + partition pruning", fontsize=9)

    w = 0.36
    ax[1].bar(x - w/2, b.scan_time_median_s, w, color=LIGHT, label="scan time (summed over tasks)")
    ax[1].bar(x + w/2, b.wall_median_rest_s, w, color=NAVY, label="wall clock")
    ax[1].axhline(b.wall_median_rest_s.iloc[-1], color=GREY, ls="--", lw=0.8)
    ax[1].text(3.45, b.wall_median_rest_s.iloc[-1] * 1.15, "fixed per-query\noverhead",
               fontsize=7, color=GREY, ha="right", va="bottom")
    ax[1].set_yscale("log"); ax[1].set_ylim(0.002, 60)
    ax[1].set_xticks(x, labels, fontsize=7.5); ax[1].set_ylabel("Seconds (median of repeats, log)")
    ax[1].set_title("Time: scan shrinks ~2000x, wall clock ~120x", fontsize=9)
    ax[1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(out / "fig3_pruning.png"); plt.close(fig)


def fig4_shuffle(out):
    s = SHUFFLE
    in_grains = s["rows_read"] - s["null_grod"]
    vals = [s["rows_read"], in_grains, s["rows_shuffled"], s["grains"]]
    labels = ["Pixels read", "Pixels in grains", "Rows shuffled\n(partial sums)", "Grains\n(final result)"]
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.bar(range(4), vals, color=[LIGHT, LIGHT, NAVY, NAVY], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.3, f"{v:,}", ha="center", fontsize=7.5)
    ax.set_yscale("log"); ax.set_ylim(1e4, 2e8)
    ax.set_xticks(range(4), labels, fontsize=7.5); ax.set_ylabel("Rows (log)")
    ax.set_title(f"GOS from pixels: {in_grains / s['rows_shuffled']:.0f}x fewer rows cross the shuffle "
                 "than pixels", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "fig4_shuffle.png"); plt.close(fig)


def fig5_quantiles(d, out):
    q = pd.read_csv(d / "d_quantiles.csv")
    eps = sorted(q.relative_error.unique())
    g = q.groupby("relative_error")
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.9))
    ax[0].loglog(eps, eps, color=GREY, ls="--", lw=0.9, label="guarantee (rank error = relativeError)")
    ax[0].loglog(eps, g.rank_error.max().reindex(eps), "o-", color=NAVY, label="observed, worst of 7 quantiles")
    ax[0].set_xlabel("relativeError setting"); ax[0].set_ylabel("Rank error (fraction of N)")
    ax[0].set_title(f"Guarantee held ({int(q.n_values.iloc[0]):,} KAM values)", fontsize=9)
    ax[0].legend(fontsize=7, frameon=False)
    cols = [LIGHT, "#5A74A8", NAVY, "#0B1733"]
    for c, e in zip(cols, eps[::-1]):
        s = q[q.relative_error == e].sort_values("p")
        ax[1].semilogy(s.p, s.abs_value_error_deg, "o-", color=c, ms=3, label=f"{e:g}")
    ax[1].set_ylim(4e-5, 40)
    ax[1].set_xlabel("Quantile p"); ax[1].set_ylabel("|approx - exact| KAM (deg, log)")
    ax[1].set_title("Value error: tails suffer at coarse settings", fontsize=9)
    ax[1].legend(title="relativeError", fontsize=7, title_fontsize=7, frameon=False, ncol=2)
    t = g.wall_s.first()
    fig.text(0.5, -0.03, "Spark time per call: " + ", ".join(f"{e:g}: {t[e]:.1f} s" for e in eps)
             + " -- flat across settings; exact quantiles by numpy on one node: 2.0 s",
             ha="center", fontsize=7.5, color=GREY)
    fig.tight_layout(); fig.savefig(out / "fig5_quantiles.png"); plt.close(fig)


def fig6_unresolved(d, vt, out):
    m = pd.read_csv(d / "e_unresolved_by_map.csv").merge(
        vt[["scan_id", "raw_equals_processed"]], on="scan_id", how="left")
    m = m.sort_values("pct_unresolved")
    y = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(6.4, 7.4))
    ax.barh(y, m.pct_unindexed, color=NAVY, height=0.7, label="unindexed (phase 0)")
    ax.barh(y, m.pct_other_phase, left=m.pct_unindexed, color=LIGHT, height=0.7,
            label="indexed as another phase")
    ax.errorbar(m.pct_unresolved, y, xerr=[m.pct_unresolved - m.tile_min_pct_unresolved,
                                           m.tile_max_pct_unresolved - m.pct_unresolved],
                fmt="none", ecolor="black", elinewidth=0.7, capsize=1.5, label="range over 12 tiles")
    cleaned = ~m.raw_equals_processed.astype(bool)
    ax.set_yticks(y, m.scan_id, fontsize=7)
    for t, c in zip(ax.get_yticklabels(), cleaned):
        if c:
            t.set_color(ORANGE); t.set_fontweight("bold")
    ax.plot([], [], "s", color=ORANGE, label="cleaned map (label in orange)")
    ax.set_xlabel("Points not indexed as austenite (% of map)")
    ax.set_title("Unresolved fraction per map (raw branch). The 9 cleaned maps are the 9 highest.",
                 fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_ylim(-0.8, len(m) - 0.2)
    fig.tight_layout(); fig.savefig(out / "fig6_unresolved.png"); plt.close(fig)


def fig7_vs_deformation(d, vt, out):
    m = pd.read_csv(d / "e_unresolved_by_map.csv").merge(
        vt[["scan_id", "raw_equals_processed", "feat_mean_kam_deg", "feat_gos_area_deg"]], on="scan_id")
    cl = ~m.raw_equals_processed.astype(bool)
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for a, col, lab in ((ax[0], "feat_mean_kam_deg", "Mean KAM (deg)"),
                        (ax[1], "feat_gos_area_deg", "GOS, area-weighted (deg)")):
        a.scatter(m.loc[~cl, col], m.loc[~cl, "pct_unresolved"], s=18, color=NAVY, label="uncleaned (n = %d)" % (~cl).sum())
        a.scatter(m.loc[cl, col], m.loc[cl, "pct_unresolved"], s=22, facecolors="none", edgecolors=ORANGE,
                  linewidths=1.2, label="cleaned (n = %d)" % cl.sum())
        r_all = spearmanr(m[col], m.pct_unresolved)[0]
        r_unc = spearmanr(m.loc[~cl, col], m.loc[~cl, "pct_unresolved"])[0]
        a.text(0.03, 0.95, f"Spearman: all 41 = {r_all:.2f}\nuncleaned 32 = {r_unc:.2f}",
               transform=a.transAxes, va="top", fontsize=7.5)
        a.set_xlabel(lab); a.set_ylabel("Unresolved (% of map)")
    ax[1].legend(fontsize=7, frameon=False, loc="center left")
    fig.suptitle("Across maps, missing points go with deformation (correlation, not yet mechanism)",
                 fontsize=9)
    fig.tight_layout(); fig.savefig(out / "fig7_unresolved_vs_deformation.png"); plt.close(fig)


def fig8_f2(d, vt, out):
    """Per-map ratios only. Pooling pixels across maps would mix maps with very
    different deformation levels, and unresolved-edge pixels come mostly from the
    most deformed maps -- a pooled profile would show a difference even with no
    effect inside any map (Simpson's paradox)."""
    f = d / "f2_ratios_by_map.csv"
    if not f.exists():
        print("  (no f2_ratios_by_map.csv: Part F not run yet, fig8 skipped)")
        return
    r = pd.read_csv(f, dtype={"ring": str}).merge(vt[["scan_id", "raw_equals_processed"]], on="scan_id", how="left")
    rings = ["1", "2", "3", "4-5"]
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.2), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for a, q in ((ax[0], "grod"), (ax[1], "kam")):
        for e, c, dx in (("unindexed", NAVY, -0.08), ("other_phase", ORANGE, 0.08)):
            g = r[r.edge == e].groupby("ring")[f"{q}_ratio"]
            med, lo, hi = (g.median().reindex(rings), g.quantile(0.25).reindex(rings), g.quantile(0.75).reindex(rings))
            x = np.arange(len(rings)) + dx
            a.errorbar(x, med, yerr=[med - lo, hi - med], fmt="o-", color=c, ms=4, capsize=2,
                       label=e.replace("_", " "))
        a.axhline(1.0, color=GREY, lw=0.8, ls="--")
        a.axhspan(0.98, 1.0, color=GREY, alpha=0.15, lw=0)
        a.set_xticks(range(len(rings)), rings)
        a.set_xlabel("Distance from edge (rings of pixels)")
        a.set_ylabel(f"{q.upper()} ratio (unresolved edge / GB edge)")
        a.set_title(f"{q.upper()}: median and IQR over maps", fontsize=9)
    ax[0].legend(fontsize=7, frameon=False, title="edge type", title_fontsize=7)
    fig.text(0.01, -0.02, "Grey band: method floor measured on a synthetic null (0.98-1.00). "
             "Ratios are computed inside each map at equal distance from the edge, then summarised over maps.",
             fontsize=7, color=GREY)
    # Panel 3: ring-1 ratio against the map's unindexed fraction. (v1 listed 41
    # map names on the y axis -- unreadable; this shows the pattern instead.)
    s1 = r[(r.ring == "1") & (r.edge == "unindexed")].dropna(subset=["grod_ratio"]).merge(
        vt[["scan_id", "pct_unindexed_raw"]], on="scan_id", how="left")
    cl = ~s1.raw_equals_processed.astype(bool).to_numpy()
    ax[2].scatter(s1.pct_unindexed_raw[~cl], s1.grod_ratio[~cl], s=16, color=NAVY,
                  label=f"uncleaned: {(s1.grod_ratio[~cl] > 1).sum()}/{(~cl).sum()} above 1")
    ax[2].scatter(s1.pct_unindexed_raw[cl], s1.grod_ratio[cl], s=20, facecolors="none", edgecolors=ORANGE,
                  linewidths=1.2, label=f"cleaned: {(s1.grod_ratio[cl] > 1).sum()}/{cl.sum()} above 1")
    ax[2].axhline(1.0, color=GREY, lw=0.8, ls="--")
    ax[2].set_xscale("log")
    ax[2].set_xlabel("Unindexed points in the map (%, log)")
    ax[2].set_ylabel("GROD ratio at ring 1")
    ax[2].set_title("Per map, ring 1 (unindexed edge)", fontsize=9)
    ax[2].legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(out / "fig8_f2_rings.png"); plt.close(fig)


def fig9_conditions(step4, out):
    """Condition table from the Step 4 join (pixels x processing conditions).
    Mean GROD over grain pixels equals area-weighted GOS (identity checked in
    Step 3 Part C). Nominal reductions; one map per condition; no error bars."""
    f = Path(step4) / "g4_condition_table.csv" if step4 else None
    if f is None or not f.exists():
        print("  (no g4_condition_table.csv: fig9 skipped)")
        return
    g = pd.read_csv(f)
    ar = g[g.schedule == "AR"]
    g = g[g.schedule != "AR"]
    temps = sorted(g.temperature_C.dropna().unique())
    cols = {400: "#9AA7BF", 600: "#C9A27E", 800: "#5A74A8", 1000: NAVY, 1200: "#0B1733"}
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
    for a, sch in zip(ax, ["3-3", "4-2"]):
        for t in temps:
            s = g[(g.schedule == sch) & (g.temperature_C == t)].sort_values("reduction_nominal_pct")
            held = t < 800
            a.plot(s.reduction_nominal_pct, s.mean_grod_deg, "o--" if held else "o-", ms=4, lw=1.2,
                   color=cols.get(int(t), GREY), label=f"{int(t)} \u00b0C" + (" (held-out)" if held else ""))
        if len(ar):
            a.plot([0], ar.mean_grod_deg, marker="*", ms=10, color=RED, ls="none", label="as-received")
        if sch == "4-2":                      # map whose file disagrees with its master row (report Sec. 6)
            q = g[(g.schedule == "4-2") & (g.temperature_C == 400) & (g.reduction_nominal_pct == 10)]
            if len(q):
                a.annotate("4-2_10_400\n(unresolved map)", (10, float(q.mean_grod_deg.iloc[0])),
                           xytext=(13, 7.6), fontsize=6.5, color=GREY,
                           arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
        a.set_xticks([0, 10, 20, 30, 40])
        a.set_xlabel("Nominal thickness reduction (%)")
        a.set_title(f"{sch} schedule", fontsize=9)
    ax[0].set_ylabel("GOS, area-weighted (deg)")
    ax[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "fig9_conditions.png"); plt.close(fig)


def fig10_f3(d, vt, out):
    """Part F3: within-grain (local) and size-matched grain-level differences, per map."""
    f = d / "f3_by_map.csv"
    if not f.exists():
        print("  (no f3_by_map.csv: fig10 skipped)")
        return
    m = pd.read_csv(f).merge(vt[["scan_id", "pct_unindexed_raw"]], on="scan_id", how="left") \
        if "pct_unindexed_raw" in vt.columns else pd.read_csv(f)
    cl = m.cleaned.astype(str).str.lower().eq("true").to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for a, (cu, co, title, ylab) in zip(ax, (
            ("a_med_dgrod_un", "a_med_dgrod_ot", "F3a local: same grain, same distance",
             "GROD touching - far (deg), median of grains"),
            ("b_dgos_un", "b_dgos_ot", "F3b grain level: same map, same size class",
             "GOS contact - no-contact grains (deg)"))):
        x = np.arange(len(m))
        order = np.argsort(m[cu].fillna(-9).to_numpy())
        y_u, y_o = m[cu].to_numpy()[order], m[co].to_numpy()[order]
        c_o = cl[order]
        a.scatter(x[~c_o], y_u[~c_o], s=14, color=NAVY, label="unindexed, uncleaned map")
        a.scatter(x[c_o], y_u[c_o], s=18, facecolors="none", edgecolors=ORANGE, linewidths=1.2,
                  label="unindexed, cleaned map")
        a.scatter(x, y_o, s=10, marker="x", color=GREY, label="other phase (control)")
        a.axhline(0, color=GREY, lw=0.8, ls="--")
        a.set_xticks([]); a.set_xlabel("maps, sorted by the unindexed result")
        a.set_ylabel(ylab, fontsize=8); a.set_title(title, fontsize=9)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=[0, 0.07, 1, 1]); fig.savefig(out / "fig10_f3.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step3", required=True, help="folder with the step3_queries.py CSVs")
    ap.add_argument("--validation", required=True, help="validation_table.csv from the store")
    ap.add_argument("--out", default=None)
    ap.add_argument("--step4", default=None, help="folder with step4 outputs (for fig9)")
    a = ap.parse_args()
    d = Path(a.step3)
    out = Path(a.out) if a.out else d / "fig"
    out.mkdir(parents=True, exist_ok=True)
    vt = pd.read_csv(a.validation)
    vt["scan_id"] = vt.scan_id.astype(str)
    fig3_pruning(d, out); fig4_shuffle(out); fig5_quantiles(d, out)
    fig6_unresolved(d, vt, out); fig7_vs_deformation(d, vt, out)
    fig8_f2(d, vt, out)
    fig9_conditions(a.step4, out)
    fig10_f3(d, vt, out)
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
