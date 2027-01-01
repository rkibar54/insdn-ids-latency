# Accuracy and inference latency of intrusion detection models on InSDN

Code, data splits and results for the paper
**"Beyond Accuracy: Hyperparameter Tuning, Class Imbalance and Inference Latency in Intrusion Detection for SDN"**.

## Contents

| Folder | Content |
|---|---|
| `data/outer_folds.npz` | Assignment of the 184,825 de-duplicated flows to the five stratified outer folds (`fold_id`), seed (42) and MD5 checksum of the label vector (`y_hash`). All experiments use this file; the code checks the checksum. |
| `code/01_nested_cv_ml_dl/` | Data preparation (`insdn_common.py`), nested CV of the conventional and gradient boosting models (`01`), deep learning models with their initial configuration (`02`), analysis tables and figures (`03`), effect of de-duplication (`04`). |
| `code/02_dl_tuning_kaggle/` | Nested randomised search (30 configurations, 3 inner folds) for DNN, CNN, GRU (`01`) and LSTM, CNN-LSTM (`02`). Run on Kaggle (GPU); the notebooks can resume an interrupted run. |
| `code/03_lightgbm_lr_ablation/` | LightGBM ablation that changes only the learning rate. |
| `code/04_latency_cpu_gpu/` | Training time and inference latency on CPU and GPU (warm-up, repetitions, CPU pinning, single-thread inference, ONNX Runtime). |
| `code/05_paper_tables/` | `make_paper_tables.py` rebuilds the main result tables from `results/`. |
| `code/06_dedup_check/` | Effect of de-duplication: 5-fold CV without removing duplicates for XGBoost and square-root-weighted CatBoost, compared with the de-duplicated protocol (Section 3.2 and Table 3 of the paper). |
| `results/r1_nested_cv/` | Per-fold metrics, all round-1 paper tables (`paper_tables_round1.zip`), selected hyperparameters per fold and all inner-CV search records of the conventional, gradient boosting and initial DL models. |
| `results/dl_tuning/` | Inner-CV scores of every DL candidate, selected configurations and per-fold test metrics of the tuned DL models. |
| `results/lightgbm_lr_ablation/` | Per-fold metrics of the learning-rate ablation. |
| `results/dedup_check/` | Overlap of test and training flows without de-duplication, per-fold metrics and the comparison with the de-duplicated protocol. |
| `results/latency_cpu_gpu/` | Latency summaries (median, p95, coefficient of variation, 95% CI), training times, raw per-call timings (`raw_timings.zip`), environment and support matrix. |

## Data

The InSDN dataset is not redistributed here. Download it from its authors
(M. S. Elsayed, N.-A. Le-Khac, A. D. Jurcut, "InSDN: A Novel SDN Intrusion Dataset", IEEE Access, 2020)
and place `Normal_data.csv`, `metasploitable-2.csv` and `OVS.csv` in a folder named `InSDN`.

## Reproducing

```
pip install -r requirements.txt
```
1. `code/01_nested_cv_ml_dl/01_ml_nested_cv.ipynb`, then `02_dl_models.ipynb`, `03_analysis.ipynb`.
2. `code/02_dl_tuning_kaggle/` (GPU recommended), `code/03_lightgbm_lr_ablation/`.
3. `code/04_latency_cpu_gpu/` on the target computer (instructions inside the notebook).
4. `python code/05_paper_tables/make_paper_tables.py`.
5. `code/06_dedup_check/06_dedup_check_final.ipynb` (effect of de-duplication).

## License

MIT (code). The result files may be reused with citation of the paper.
