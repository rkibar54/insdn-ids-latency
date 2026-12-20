"""
InSDN revizyon deneyleri - ortak yardimci modul.

01_ml_nested_cv.ipynb, 02_dl_models.ipynb ve 03_analysis.ipynb bu dosyayi kullanir.
Boylece veri hazirlama, DIS fold'lar ve metrik hesaplari tum deneylerde birebir aynidir
(Hakem 1 madde 3: eslestirilmis istatistiksel testler ancak boyle mumkun).

Bu dosyayi notebook'larla ayni klasore koyun. InSDN CSV'leri ./InSDN/ altinda olmali.
"""
import os
import json
import time
import hashlib
import platform
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (precision_recall_fscore_support, accuracy_score,
                             f1_score, make_scorer)

# =====================================================================
# AYARLAR  (tum notebook'lar icin tek yer; degistirirseniz HEPSINI yeniden calistirin)
# =====================================================================
CFG = dict(
    DATA_DIR="InSDN",
    FILES=["Normal_data.csv", "metasploitable-2.csv", "OVS.csv"],
    OUT_DIR="results",
    SEED=42,
    N_OUTER=5,        # dis fold sayisi: raporlanan TUM metrikler bu fold'larin test kisimlarindan
    N_INNER=3,        # ic fold sayisi: hiperparametre aramasi (yalnizca dis egitim kismi icinde)
    N_ITER=30,        # RandomizedSearchCV butcesi (makaledeki ile ayni)
    DEDUP=True,       # birebir ayni satirlari at (ayni satirin hem egitimde hem testte olmasini engeller)
    FEATURE_SETS=["full", "sdn48"],
)

DROP = ['Flow ID', 'Src IP', 'Src Port', 'Dst IP', 'Dst Port', 'Timestamp']

SDN48 = [
    'Protocol', 'Flow Duration', 'Tot Fwd Pkts', 'Tot Bwd Pkts', 'TotLen Fwd Pkts', 'TotLen Bwd Pkts',
    'Fwd Pkt Len Max', 'Fwd Pkt Len Min', 'Fwd Pkt Len Mean', 'Fwd Pkt Len Std',
    'Bwd Pkt Len Max', 'Bwd Pkt Len Min', 'Bwd Pkt Len Mean', 'Bwd Pkt Len Std',
    'Flow Byts/s', 'Flow Pkts/s', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
    'Fwd IAT Tot', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min',
    'Bwd IAT Tot', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min',
    'Fwd Header Len', 'Bwd Header Len', 'Fwd Pkts/s', 'Bwd Pkts/s',
    'Pkt Len Min', 'Pkt Len Max', 'Pkt Len Mean', 'Pkt Len Std', 'Pkt Len Var', 'Pkt Size Avg',
    'Active Mean', 'Active Std', 'Active Max', 'Active Min', 'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min']

MINORITY = ["U2R", "BOTNET", "Web-Attack", "BFA"]


# =====================================================================
# VERI
# =====================================================================
def load_insdn(cfg=CFG, verbose=True):
    """InSDN'i yukler, temizler; her adimdaki sinif sayilarini dondurur (Tablo 3 icin)."""
    paths = [os.path.join(cfg["DATA_DIR"], f) for f in cfg["FILES"]]
    df = pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)
    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)

    info = {"n_raw": int(len(df)),
            "counts_raw": {k: int(v) for k, v in df["Label"].value_counts().items()}}

    df = df.drop(columns=[c for c in DROP if c in df.columns])
    feat_cols = [c for c in df.columns if c != "Label"]
    df[feat_cols] = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    n0 = len(df)
    df = df.dropna().reset_index(drop=True)
    info["n_dropped_nan_inf"] = int(n0 - len(df))
    info["counts_clean"] = {k: int(v) for k, v in df["Label"].value_counts().items()}

    # Tekrar eden satirlar: birebir ayni (ozellik+etiket) ve celiskili (ayni ozellik, farkli etiket)
    h = pd.util.hash_pandas_object(df[feat_cols], index=False)
    info["n_exact_duplicates"] = int(df.duplicated().sum())
    lab_per_hash = df.groupby(h.values)["Label"].nunique()
    info["n_conflicting_feature_vectors"] = int((lab_per_hash > 1).sum())
    info["exact_duplicates_per_class"] = {k: int(v) for k, v in
                                          df[df.duplicated()]["Label"].value_counts().items()}
    if cfg["DEDUP"]:
        df = df.drop_duplicates().reset_index(drop=True)
    info["dedup"] = bool(cfg["DEDUP"])
    info["n_final"] = int(len(df))
    info["counts_final"] = {k: int(v) for k, v in df["Label"].value_counts().items()}
    info["n_features_full"] = len(feat_cols)
    info["feature_names_full"] = feat_cols

    missing = [c for c in SDN48 if c not in df.columns]
    if missing:
        raise ValueError(f"SDN48 ozelliklerinden eksik olanlar: {missing}")

    class_names = sorted(df["Label"].unique())
    info["class_names"] = class_names
    y = np.array([class_names.index(v) for v in df["Label"]], dtype=np.int64)

    # Kucuk sinif kontrolu (nested CV icin her sinifta yeterli ornek olmali)
    min_needed = cfg["N_OUTER"] * cfg["N_INNER"]
    for c, n in info["counts_final"].items():
        if n < min_needed:
            warnings.warn(f"'{c}' sinifinda {n} ornek var (< N_OUTER*N_INNER={min_needed}). "
                          f"Ic fold'larda bu sinif cok az temsil edilecek.")

    if verbose:
        print(f"Ham satir: {info['n_raw']:,} | NaN/inf atilan: {info['n_dropped_nan_inf']:,} | "
              f"birebir tekrar: {info['n_exact_duplicates']:,} | celiskili vektor: "
              f"{info['n_conflicting_feature_vectors']:,} | final: {info['n_final']:,}")
        print(pd.DataFrame({"clean": info["counts_clean"], "final": info["counts_final"]}).to_string())
    return df, y, class_names, info


def make_feature_sets(df):
    feats_full = [c for c in df.columns if c != "Label"]
    return {
        "full": dict(X=df[feats_full].to_numpy(dtype=np.float32), names=feats_full),
        "sdn48": dict(X=df[SDN48].to_numpy(dtype=np.float32), names=list(SDN48)),
    }


def get_outer_folds(y, cfg=CFG):
    """Dis fold'lari bir kez uretir ve diske kaydeder; sonraki tum notebook'lar AYNI fold'lari kullanir."""
    os.makedirs(cfg["OUT_DIR"], exist_ok=True)
    path = os.path.join(cfg["OUT_DIR"], "outer_folds.npz")
    yh = hashlib.md5(np.ascontiguousarray(y).tobytes()).hexdigest()
    if os.path.exists(path):
        d = np.load(path, allow_pickle=False)
        if str(d["y_hash"]) == yh and int(d["n_outer"]) == cfg["N_OUTER"] and int(d["seed"]) == cfg["SEED"]:
            fold_id = d["fold_id"]
            print(f"Dis fold'lar diskten yuklendi: {path}")
        else:
            raise RuntimeError("outer_folds.npz mevcut veriyle/ayarlarla uyusmuyor. "
                               "Ayarlari degistirdiyseniz results klasorunu silip bastan calistirin.")
    else:
        fold_id = np.full(len(y), -1, dtype=np.int64)
        skf = StratifiedKFold(cfg["N_OUTER"], shuffle=True, random_state=cfg["SEED"])
        for k, (_, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            fold_id[te] = k
        np.savez(path, fold_id=fold_id, y_hash=yh, n_outer=cfg["N_OUTER"], seed=cfg["SEED"])
        print(f"Dis fold'lar olusturuldu ve kaydedildi: {path}")
    return [(np.where(fold_id != k)[0], np.where(fold_id == k)[0]) for k in range(cfg["N_OUTER"])]


# =====================================================================
# METRIKLER
# =====================================================================
def fold_metric_rows(feat, model, fold, y_true, y_pred, class_names):
    K = len(class_names)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(K)), zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    base = dict(feat=feat, model=model, fold=int(fold), accuracy=acc)
    rows = [dict(base, cls=class_names[i], precision=p[i], recall=r[i], f1=f[i], support=int(s[i]),
                 tp=int(((y_true == i) & (y_pred == i)).sum())) for i in range(K)]
    rows.append(dict(base, cls="MACRO", precision=p.mean(), recall=r.mean(), f1=f.mean(), support=int(s.sum())))
    w = s / s.sum()
    rows.append(dict(base, cls="WEIGHTED", precision=(p * w).sum(), recall=(r * w).sum(),
                     f1=(f * w).sum(), support=int(s.sum())))
    nidx = class_names.index("Normal")
    pb, rb, fb, _ = precision_recall_fscore_support((y_true != nidx).astype(int), (y_pred != nidx).astype(int),
                                                    average="binary", zero_division=0)
    rows.append(dict(base, cls="MERGED(binary)", precision=pb, recall=rb, f1=fb,
                     support=int((y_true != nidx).sum())))
    return rows


def align_proba(proba, model_classes, K):
    full = np.zeros((proba.shape[0], K), dtype=np.float32)
    full[:, np.asarray(model_classes, dtype=int)] = proba
    return full


def make_search_scoring(class_names, minority=MINORITY):
    """Arama sirasinda macro-F1'e ek olarak azinlik sinif F1'lerini de kaydeder (Hakem 1 madde 2)."""
    sc = {"f1_macro": "f1_macro", "accuracy": "accuracy"}
    for c in minority:
        if c in class_names:
            i = class_names.index(c)
            sc[f"f1_{c}"] = make_scorer(f1_score, labels=[i], average="macro", zero_division=0)
    return sc


# =====================================================================
# GECIKME (Hakem 2: per-flow inference latency)
# =====================================================================
def measure_latency(predict_fn, X, n_single=300, n_batch_max=20000, repeats=3, seed=42):
    """
    Tek is parcacigi (threadpool_limits=1) altinda akis basina cikarim suresi (mikrosaniye).
      us_batch          : toplu tahmin suresi / satir sayisi (medyan, `repeats` tekrar)
      us_single_median  : tek akis (1 satir) tahmini, medyan
      us_single_p95     : tek akis tahmini, 95. yuzdelik (gercek zamanli kullanim icin onemli)
    """
    from threadpoolctl import threadpool_limits
    rng = np.random.RandomState(seed)
    with threadpool_limits(limits=1):
        predict_fn(X[:10])  # isinma
        nb = min(len(X), n_batch_max)
        Xb = X[rng.choice(len(X), nb, replace=False)]
        tb = []
        for _ in range(repeats):
            t = time.perf_counter(); predict_fn(Xb); tb.append(time.perf_counter() - t)
        idx = rng.choice(len(X), min(n_single, len(X)), replace=False)
        ts = np.empty(len(idx))
        for j, i in enumerate(idx):
            t = time.perf_counter(); predict_fn(X[i:i + 1]); ts[j] = time.perf_counter() - t
    return dict(us_batch=float(np.median(tb) / nb * 1e6),
                us_single_median=float(np.median(ts) * 1e6),
                us_single_p95=float(np.percentile(ts, 95) * 1e6))


# =====================================================================
# ISTATISTIK
# =====================================================================
def ci95_t(x):
    x = np.asarray(x, float); n = len(x)
    return float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan


def wilson_ci(k, n, alpha=0.05):
    """Kucuk n icin oran (recall) guven araligi. U2R gibi 17 ornekli siniflarda fold-std'den daha durust."""
    if n == 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    ph = k / n
    den = 1 + z ** 2 / n
    c = (ph + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def corrected_resampled_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) duzeltilmis yeniden ornekleme t-testi. CV fold'lari bagimsiz olmadigi icin
    klasik eslestirilmis t-testi I. tip hatayi sisirir; bu duzeltme onu dengeler."""
    d = np.asarray(b, float) - np.asarray(a, float)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return np.nan, np.nan
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), k - 1)
    return float(t), float(p)


def paired_tests(a, b, n_train, n_test):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    out = dict(mean_a=a.mean(), mean_b=b.mean(), mean_diff=d.mean(), sd_diff=d.std(ddof=1))
    if np.allclose(d, 0):
        out.update(t_p=1.0, corr_t_p=1.0, wilcoxon_p=1.0)
        return out
    out["t_p"] = float(stats.ttest_rel(b, a).pvalue)
    out["corr_t"], out["corr_t_p"] = corrected_resampled_ttest(a, b, n_train, n_test)
    try:
        out["wilcoxon_p"] = float(stats.wilcoxon(b, a).pvalue)
    except ValueError:
        out["wilcoxon_p"] = np.nan
    return out


def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok]); m = ok.sum()
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[ok][idx]))
    tmp = np.empty(m); tmp[idx] = adj
    out[ok] = tmp
    return out


def append_csv(path, df):
    """Sutunlari farkli olabilen satirlari guvenle ekler (oku + birlestir + yaz)."""
    if os.path.exists(path):
        df = pd.concat([pd.read_csv(path, low_memory=False), df], ignore_index=True)
    df.to_csv(path, index=False)


# =====================================================================
# SONUC DEPOSU (uzun calismalar icin kaldigi yerden devam)
# =====================================================================
class ResultStore:
    """Her (ozellik seti, model, fold) bittiginde sonuclari diske ekler.
    Notebook yarida kesilirse tekrar calistirildiginda biten isleri atlar."""

    def __init__(self, out_dir, prefix):
        self.out_dir = out_dir
        self.oof_dir = os.path.join(out_dir, "oof")
        os.makedirs(self.oof_dir, exist_ok=True)
        self.metrics_path = os.path.join(out_dir, f"{prefix}_fold_metrics.csv")
        self.lat_path = os.path.join(out_dir, f"{prefix}_latency_time.csv")

    def _append(self, path, df):
        append_csv(path, df)

    def done(self, feat, model, fold):
        if not os.path.exists(self.lat_path):
            return False
        d = pd.read_csv(self.lat_path)
        return bool(((d.feat == feat) & (d.model == model) & (d.fold == fold)).any())

    def save(self, feat, model, fold, rows, lat, proba, te_idx):
        np.savez_compressed(os.path.join(self.oof_dir, f"{feat}__{model}__fold{fold}.npz"),
                            idx=te_idx, proba=proba.astype(np.float32))
        self._append(self.metrics_path, pd.DataFrame(rows))
        self._append(self.lat_path, pd.DataFrame([dict(feat=feat, model=model, fold=int(fold), **lat)]))


def load_oof(out_dir, feat, model, n, K):
    """Bir modelin tum dis fold tahminlerini birlestirir -> (n, K) olasilik matrisi."""
    P = np.full((n, K), np.nan, dtype=np.float32)
    d = os.path.join(out_dir, "oof")
    files = [f for f in os.listdir(d) if f.startswith(f"{feat}__{model}__fold")]
    for f in files:
        z = np.load(os.path.join(d, f))
        P[z["idx"]] = z["proba"]
    if np.isnan(P).any():
        return None
    return P


# =====================================================================
# ORTAM KAYDI (Hakem 2: donanim/yazilim seffafligi)
# =====================================================================
def save_environment(out_dir, name, extra=None):
    import sklearn
    env = {"python": platform.python_version(), "os": platform.platform(),
           "processor": platform.processor(), "logical_cpus": os.cpu_count(),
           "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__}
    for lib in ["lightgbm", "xgboost", "catboost", "torch"]:
        try:
            env[lib] = __import__(lib).__version__
        except Exception:
            pass
    try:
        import psutil
        env["ram_gb"] = round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except Exception:
        pass
    if extra:
        env.update(extra)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"environment_{name}.json"), "w") as f:
        json.dump(env, f, indent=1)
    return env
