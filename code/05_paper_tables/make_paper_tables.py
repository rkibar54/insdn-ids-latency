"""Rebuild the main result tables of the paper from the stored result files.

Usage:  python make_paper_tables.py            (run from this folder)
Output: CSV tables in ./tables/

Inputs (all in ../../results/):
  r1_nested_cv/ml_fold_metrics.csv, dl_fold_metrics.csv, paper/T_auc_ap_all.csv
  dl_tuning/run_A, run_B/tuned_fold_metrics.csv, best_params.csv
  latency_cpu_gpu/latency_summary.csv, fit_times.csv
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2] / "results"
OUT = Path(__file__).resolve().parent / "tables"; OUT.mkdir(exist_ok=True)

ml = pd.read_csv(ROOT / "r1_nested_cv/ml_fold_metrics.csv")
dl = pd.read_csv(ROOT / "r1_nested_cv/dl_fold_metrics.csv")          # initial DL configurations (+ FT-Transformer)
tm = pd.concat([pd.read_csv(ROOT / f"dl_tuning/run_{t}/tuned_fold_metrics.csv") for t in "AB"])
tm = tm[tm.n_candidates == 30].drop(columns="n_candidates")          # 30-candidate nested search
bp = pd.concat([pd.read_csv(ROOT / f"dl_tuning/run_{t}/best_params.csv") for t in "AB"])
bp = bp[bp.n_candidates == 30]
allm = pd.concat([ml, dl, tm], ignore_index=True)
MAC = allm[allm.cls == "MACRO"].pivot_table(index=["feat", "fold"], columns="model", values="f1")

TREES = ["ExtraTrees", "RandomForest", "XGBoost", "CatBoost", "LogisticRegression", "LightGBM_default",
         "XGBoost_sqrtbal", "CatBoost_sqrtbal", "LightGBM_tuned", "XGBoost_tuned", "CatBoost_tuned"]
DL = ["DNN_tuned", "CNN_tuned", "LSTM_tuned", "GRU_tuned", "CNN_LSTM_tuned", "Transformer"]
REF = "CatBoostExt_tuned"
CLS = ["Normal", "Probe", "DoS", "DDoS", "BFA", "Web-Attack", "BOTNET", "U2R", "MACRO"]


def paired_tests(a, b, k=5, test_train_ratio=0.25):
    """mean difference, paired t-test p, corrected resampled t-test p (Nadeau & Bengio)"""
    d = np.asarray(a) - np.asarray(b); m, v = d.mean(), d.var(ddof=1)
    pt = 2 * stats.t.sf(abs(m / np.sqrt(v / k)), k - 1)
    pc = 2 * stats.t.sf(abs(m / np.sqrt((1 / k + test_train_ratio) * v)), k - 1)
    return m, pt, pc


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j]); adj[j] = min(1, run)
    return adj


# 1. per-class F1 (mean, std) for all models in the main tables
for f in ["full", "sdn48"]:
    S = allm[(allm.feat == f) & allm.model.isin(TREES + [REF] + DL) & allm.cls.isin(CLS)]
    S.groupby(["model", "cls"]).f1.agg(["mean", "std"]).unstack().round(3).to_csv(OUT / f"main_{f}.csv")

# 2. initial vs tuned DL
rows = []
for m in ["DNN", "CNN", "LSTM", "GRU", "CNN_LSTM"]:
    for f in ["full", "sdn48"]:
        d, pt, pc = paired_tests(MAC.loc[f][m + "_tuned"], MAC.loc[f][m])
        b = bp[(bp.feat == f) & (bp.model == m)]
        rows.append(dict(model=m, feat=f, initial=MAC.loc[f][m].mean(), tuned=MAC.loc[f][m + "_tuned"].mean(), delta=d,
                         p_corrected=pc, inner_gain=(b.inner_best_f1_macro - b.inner_r1_f1_macro).mean()))
pd.DataFrame(rows).round(4).to_csv(OUT / "dl_initial_vs_tuned.csv", index=False)

# 3. tests against CatBoost-Ext (Holm over 17 comparisons per feature set) and Friedman test
for f in ["full", "sdn48"]:
    M = MAC.loc[f]; T = []
    for m in TREES + DL:
        d, pt, pc = paired_tests(M[m], M[REF]); T.append(dict(model=m, delta=d, p_t=pt, p_c=pc))
    T = pd.DataFrame(T); T["p_holm"] = holm(T.p_c.values); T.round(4).to_csv(OUT / f"tests_{f}.csv", index=False)
    FR = [m for m in TREES + [REF] + DL if m not in ("XGBoost_sqrtbal", "CatBoost_sqrtbal")]   # 16 models
    chi2, p = stats.friedmanchisquare(*[M[m] for m in FR])
    ranks = M[FR].rank(axis=1, ascending=False).mean().sort_values()
    ranks.round(2).to_csv(OUT / f"friedman_ranks_{f}.csv", header=["avg_rank"])
    print(f"Friedman {f}: chi2={chi2:.1f}, p={p:.2e}")

# 4. U2R precision / recall / F1 / AP of the class-weighting variants
AP = pd.read_csv(ROOT / "r1_nested_cv/paper/T_auc_ap_all.csv"); rows = []
for m in ["CatBoost", "CatBoost_sqrtbal", "CatBoost_bal", "XGBoost", "XGBoost_sqrtbal", REF]:
    for f in ["full", "sdn48"]:
        x = allm[(allm.feat == f) & (allm.model == m) & (allm.cls == "U2R")]
        rows.append(dict(model=m, feat=f, precision_mean=x.precision.mean(), detected=int(x.tp.sum()), of=17,
                         f1_mean=x.f1.mean(),
                         ap=AP[(AP.feat == f) & (AP.model == m) & (AP.cls == "U2R")].avg_precision.iloc[0]))
pd.DataFrame(rows).round(3).to_csv(OUT / "u2r_detail.csv", index=False)

# 5. latency and training time (CPU / GPU), timing fold
L = pd.read_csv(ROOT / "latency_cpu_gpu/latency_summary.csv"); F = pd.read_csv(ROOT / "latency_cpu_gpu/fit_times.csv")
L = L[L["mode"].isin(["single", "full"])]
L.pivot_table(index=["feat", "model"], columns=["device", "runtime", "mode"],
              values=["us_per_flow_median", "us_per_flow_p95"]).round(2).to_csv(OUT / "latency.csv")
F.pivot_table(index=["feat", "model"], columns="device", values="fit_s").round(1).to_csv(OUT / "training_time.csv")
print("tables written to", OUT)
