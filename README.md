# Distributed Discovery of Local Deformation States in Hot-Rolled SS316L from EBSD Data

COMP 851 Big Data Analytics, North Carolina A&T State University, Fall 2026
**Team:** Prithu Piyas Dhar (Lead) · Ebenezer Ashimolowo (Member)

We analyse every point of 41 electron backscatter diffraction (EBSD) maps of hot-rolled SS316L stainless steel (20.6 million points) with Apache Spark. The maps come from 40 rolling conditions (2 roll-speed schedules × 5 temperatures × 4 thickness reductions) plus the as-received plate. Instead of reducing each map to a few averages, we:

- **query** the points through a partitioned Parquet store (push-down, MapReduce with combiners, broadcast joins);
- **test** whether points the microscope fails to index are missing at random;
- **cluster** 17.5 million points into local deformation states (Spark MLlib k-means);
- **predict** mechanical properties from processing and microstructure (linear/ridge regression, Spark ML pipelines with nested cross-validation);
- **compare** three ways to train a classifier (scikit-learn, MLlib global model, RDD local ensemble);
- **measure** where Spark helps and where it does not (Spark vs scikit-learn, speedup, scaleup, sizeup).

![Pipeline](docs/figures/pipeline.png)

## Main results

| Question | Result |
|---|---|
| Is the crystallography correct? | Matches the vendor software on 41/41 maps; GOS vs. the project's master database r = 0.994. Unit tests 21/21. |
| Are non-indexed points missing at random? | No. Inside the same grain, pixels next to non-indexed points have +0.97° higher GROD (every rolled map); 68–89% remains after correcting for pattern quality. A decision tree predicts where indexing fails on unseen maps (ROC AUC 0.81). |
| How many local deformation states? | k = 4, the largest k reproduced on every k-means restart. |
| Do states predict properties better than map averages? | No: equal (yield strength R² 0.88 both). Microstructure beats processing for strength (0.88 vs 0.82); processing is better for ductility. |
| Spark vs single computer (k-means, 17.5 M points, one core) | scikit-learn ≈ 32× faster per iteration; both find the same states (ARI 0.98). |
| Three ML approaches (classification) | scikit-learn AUC 0.811 (243 s); MLlib global 0.779 (1,772 s); RDD local ensemble 0.810–0.815 (226–260 s). |
| Scalability (12-core laptop) | Speedup 2.0× at 12 cores (hybrid CPU: only 2 performance cores); sizeup better than linear (8.25× data → 4.5× time). |

Full numbers are in [`results/`](results/).

## Repository layout

```
code/      all scripts, in run order (see below); run them from inside this folder
results/   summary tables of every measurement reported in the presentation
docs/      figures (and the final presentation slides)
data/      description of the data (the data themselves are not included)
```

## Data availability

The raw EBSD files (Oxford Instruments H5OINA) and the derived Parquet store belong to the NSF ERC HAMMER project and are **not included**. [`data/README.md`](data/README.md) describes what the scripts expect. The crystallography tests (`code/test_ebsd_core.py`) need no data and can be run by anyone.

## Setup

Python 3.11, Java 17 and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

The project was run on Google Colab (Steps 1–10) and on a Windows laptop (Step 11). On Colab, PySpark and Java are already available.

## Run order

Run from inside `code/`. Replace `H5DIR`, `STORE`, `BASE` and `FEATURES` with your folders. Every analysis step excludes map `4-2_10_400` (the archived file is a different map; see the report).

| Step | Script | Purpose |
|---|---|---|
| 0 | `python test_ebsd_core.py` | 21 checks of the crystallography (no data needed) |
| 1 | `python phase1_inventory.py H5DIR` | Inventory of the 41 HDF5 files (no Spark) |
| 2 | `python phase1_convert.py --h5dir H5DIR --inventory phase1_out/inventory.csv --out STORE --engine spark --workers 2` | Crystallography + validation gate → Parquet store (map × tile) |
| 3 | `python step3_queries.py --store STORE --exclude 4-2_10_400` | Push-down, MapReduce, joins, quantiles, missing-point tests (parts a–f, f3, f4) |
| 3b | `python step3_figures.py --step3 STEP3_OUT --validation STORE/validation_table.csv` | Figures for Step 3 |
| 4 | `python step4_course_concepts.py --store STORE --out OUT` | Course techniques on real data (RDD/DF/SQL, UDFs, broadcast, accumulators, caching) |
| 5 | `python step5_features.py --store STORE --out FEATURES` | Per-point feature table (17.8 M rows) |
| 6 | `python step6_stageA.py --features FEATURES --out BASE/stageA_out --mode sweep --exclude 4-2_10_400` | k-means sweep k = 2–12 |
|   | `python step6_stageA.py ... --mode fit --k 4 --sets noq` | Final k-means fit on all points |
| 7 | `python step7_stageBC.py --labels BASE/stageA_labels/noq_k4 --features FEATURES --conditions BASE/conditions.csv --validation STORE/validation_table.csv --out BASE/stageBC_out --exclude 4-2_10_400` | State fractions per map; property models (add `--spark-ml` for nested CV) |
| 8 | `python step8_predictor.py build ...` / `predict ...` / `forward ...` | Saved predictor (see the script header for arguments) |
| 9 | `python step9_benchmark.py --features FEATURES --out BASE/bench_out --exclude 4-2_10_400` | Spark MLlib vs scikit-learn k-means |
| 10 | `python step10_classify.py --features FEATURES --out BASE/class_out --exclude 4-2_10_400` | Three classification approaches (Assignment 06 design) |
| 11 | `python step11_scalability.py --features FEATURES --out scal_out --exclude 4-2_10_400 --predictor predictor.json` | Speedup, scaleup, sizeup |

Each script's header explains its inputs, outputs and options.

## Use of AI

Code, analyses and text were developed with help from an AI assistant (Claude, Anthropic): coding, debugging, figure generation and writing support. Study design, validation criteria and interpretation are the team's. Every number reported comes from script outputs run by the team.

## Acknowledgment

Data: NSF Engineering Research Center for Hybrid Autonomous Manufacturing: Moving from Evolution to Revolution (HAMMER).
