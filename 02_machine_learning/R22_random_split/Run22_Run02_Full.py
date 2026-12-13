#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SCAPS-ML Run22 Strict
Independent full rerun: does not read/write legacy SCAPS_ML_Run02_Strict outputs.
=====================

Formal workflow for four SCAPS datasets:
    A3BX3, A3BX, ABX3, Combined

Models (fixed order):
    CatBoost -> XGBoost -> LightGBM -> RandomForest

Targets (fixed order within each model):
    Voc -> Jsc -> FF -> PCE

Strict rules:
1. Raw24 numerical inputs only; no family/material labels.
2. Each dataset is split ONCE (80% train / 20% test, seed=42).
3. The exact same train/test row indices are reused by all models and all targets.
4. Hyperparameter tuning is performed ONLY inside the 80% training set.
5. Training-side tuning uses shuffled 5-fold KFold CV (seed=42).
6. Primary selection metric is CV RMSE (lower is better).
7. Final winner for each Dataset x Target is selected by CV RMSE,
   NOT by test-set R2.
8. The held-out test set is never used for model selection or tuning.
9. Every task saves parameters, full CV results, metrics, predictions, plots,
   and the fitted model.
10. Optional 10-seed robustness is run only for CV-selected winners.
11. Final interpretation for each CV-selected winner is performed ONLY on the
    untouched held-out 20% test set: SHAP + permutation importance.
12. Run22 interpretation never uses training rows.

Designed for direct SSH execution with conservative parallelism:
    SearchCV workers = 8
    each individual model fit = 1 thread
"""

# ---------------------------------------------------------------------
# Direct-run CPU/thread limits: set BEFORE NumPy / sklearn imports
# ---------------------------------------------------------------------
import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# Suppress the repeated old-glibc XGBoost FutureWarning in this server environment.
os.environ.setdefault(
    "PYTHONWARNINGS",
    "ignore:Your system has an old version of glibc:FutureWarning"
)

import sys
import json
import math
import hashlib
import platform
import warnings
from copy import deepcopy
from pathlib import Path
from datetime import datetime
from importlib import metadata

warnings.filterwarnings(
    "ignore",
    message=r"Your system has an old version of glibc.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module=r"xgboost(\..*)?"
)

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from joblib import dump, load
from sklearn.base import clone
from sklearn.model_selection import train_test_split, KFold, RandomizedSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

# SHAP is optional; if unavailable, fallback is explicitly labelled.
try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    shap = None
    SHAP_AVAILABLE = False


# =====================================================================
# 0. USER CONFIGURATION
# =====================================================================

ROOT = Path.cwd()

DATASETS = {
    "A3BX3": ROOT / "A3BX3_dedup.csv",
    "A3BX": ROOT / "A3BX_dedup.csv",
    "ABX3": ROOT / "ABX3_dedup.csv",
    "Combined": ROOT / "Combined_A3BX3_A3BX_ABX3_dedup.csv",
}

FEATURES = [
    "Abs_Thickness_nm",
    "Abs_Eg_eV",
    "Abs_Chi_eV",
    "Abs_Eps_r",
    "Abs_mu_n",
    "Abs_mu_p",
    "Abs_log10_NA",
    "Abs_log10_Nt",

    "ETL_Thickness_nm",
    "ETL_Eg_eV",
    "ETL_Chi_eV",
    "ETL_Eps_r",
    "ETL_mu_n",
    "ETL_mu_p",
    "ETL_log10_ND",
    "ETL_log10_Nt",

    "HTL_Thickness_nm",
    "HTL_Eg_eV",
    "HTL_Chi_eV",
    "HTL_Eps_r",
    "HTL_mu_n",
    "HTL_mu_p",
    "HTL_log10_NA",
    "HTL_log10_Nt",
]

TARGETS = ["Voc", "Jsc", "FF", "PCE"]

# User-requested model order.
MODELS = ["CatBoost", "XGBoost", "LightGBM", "RandomForest"]

OUTPUT_ROOT = ROOT / "Run22_Run02_Strict_Full_outputs"

SEED_MAIN = 42
TEST_SIZE = 0.20
CV_SPLITS = 5
N_ITER_SEARCH = 30
N_JOBS_SEARCH = 8

# Optional post-analysis.
RUN_10SEED = True
RUN_HELDOUT_INTERPRETATION = True
ROBUST_SEEDS = [0, 7, 21, 42, 77, 100, 123, 2024, 2025, 2026]

# Strict held-out interpretation settings.
# None = use every untouched test row (recommended; Combined is ~2000 rows).
SHAP_MAX_ROWS_PER_TEST = None
PERM_REPEATS = 10
SAVE_ROW_LEVEL_SHAP = True
# XGBoost predictions can differ at ~1e-6 after joblib reload / CSV round-trip
# because the predictor uses float32-level arithmetic. This tolerance is
# only for serialization verification; it does NOT affect any metric, model,
# SHAP value, permutation score, or winner selection.
MODEL_RELOAD_ATOL = 1e-5

# Resume safely from completed task folders.
RESUME = True

EXPECTED_COLUMNS = FEATURES + TARGETS

RUN_LOG = OUTPUT_ROOT / "RUN22_internal.log"


# =====================================================================
# 1. UTILITIES
# =====================================================================

def log(msg=""):
    """Print and also append to an internal text log."""
    print(msg, flush=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with RUN_LOG.open("a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


def now_text():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def json_safe(obj):
    """Convert NumPy / Path objects into JSON-serializable Python types."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, ensure_ascii=False, indent=2)


def file_sha256(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def package_version(name):
    try:
        return metadata.version(name)
    except Exception:
        return "unknown"


def metrics_dict(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(math.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
    }


def make_dirs():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "FINAL_SUMMARY").mkdir(exist_ok=True)
    (OUTPUT_ROOT / "10_SEED_ROBUSTNESS").mkdir(exist_ok=True)
    (OUTPUT_ROOT / "HELDOUT_INTERPRETATION").mkdir(exist_ok=True)
    (OUTPUT_ROOT / "HELDOUT_INTERPRETATION" / "SHAP").mkdir(exist_ok=True)
    (OUTPUT_ROOT / "HELDOUT_INTERPRETATION" / "PERMUTATION").mkdir(exist_ok=True)


def save_environment_and_config():
    env = {
        "generated_at": now_text(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": package_version("numpy"),
        "pandas": package_version("pandas"),
        "scikit-learn": package_version("scikit-learn"),
        "matplotlib": package_version("matplotlib"),
        "joblib": package_version("joblib"),
        "xgboost": package_version("xgboost"),
        "lightgbm": package_version("lightgbm"),
        "catboost": package_version("catboost"),
        "shap": package_version("shap") if SHAP_AVAILABLE else "NOT_AVAILABLE",
    }
    save_json(OUTPUT_ROOT / "environment_versions.json", env)

    cfg = {
        "datasets": {k: str(v) for k, v in DATASETS.items()},
        "features": FEATURES,
        "targets": TARGETS,
        "models": MODELS,
        "seed_main": SEED_MAIN,
        "test_size": TEST_SIZE,
        "cv_splits": CV_SPLITS,
        "cv_shuffle": True,
        "n_iter_search": N_ITER_SEARCH,
        "n_jobs_search": N_JOBS_SEARCH,
        "primary_model_selection_metric": "CV_RMSE_Mean (lower is better)",
        "test_set_used_for_model_selection": False,
        "run_10seed": RUN_10SEED,
        "robust_seeds": ROBUST_SEEDS,
        "run_heldout_interpretation": RUN_HELDOUT_INTERPRETATION,
        "interpretation_scope": "CV-selected winners; untouched held-out 20% test only",
        "permutation_repeats": PERM_REPEATS,
        "shap_max_rows_per_test": SHAP_MAX_ROWS_PER_TEST,
        "model_reload_atol": MODEL_RELOAD_ATOL,
        "resume": RESUME,
    }
    save_json(OUTPUT_ROOT / "run_config.json", cfg)


# =====================================================================
# 2. DATA VALIDATION + ONE FIXED SPLIT PER DATASET
# =====================================================================

def load_and_validate_dataset(dataset_name, csv_path):
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing dataset: {csv_path}")

    df = pd.read_csv(csv_path)

    # Strict schema check.
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]

    if missing_cols:
        raise ValueError(
            f"{dataset_name}: missing required columns: {missing_cols}"
        )
    if extra_cols:
        raise ValueError(
            f"{dataset_name}: unexpected extra columns found: {extra_cols}\n"
            "Run22 strict mode expects exactly 24 input features + 4 targets."
        )

    # Force exact expected column order.
    df = df[EXPECTED_COLUMNS].copy()

    # Strict numeric validation.
    for col in EXPECTED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")

    missing_values = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    inf_values = int(np.isinf(df.to_numpy(dtype=float)).sum())

    if missing_values != 0:
        raise ValueError(f"{dataset_name}: found {missing_values} missing values.")
    if inf_values != 0:
        raise ValueError(f"{dataset_name}: found {inf_values} infinite values.")
    if duplicate_rows != 0:
        raise ValueError(
            f"{dataset_name}: found {duplicate_rows} exact duplicate rows. "
            "Strict Run22 expects deduplicated input files."
        )

    # One single split for the entire dataset, reused everywhere.
    all_idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        all_idx,
        test_size=TEST_SIZE,
        random_state=SEED_MAIN,
        shuffle=True,
    )
    train_idx = np.asarray(train_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)

    # Data-fingerprint guard: never silently reuse models trained on a different CSV.
    current_sha256 = file_sha256(csv_path)
    info_dir = OUTPUT_ROOT / dataset_name / "00_Data_Info"
    old_info_path = info_dir / "data_info.json"

    if RESUME and old_info_path.exists():
        try:
            with old_info_path.open("r", encoding="utf-8") as f:
                old_info = json.load(f)
            old_sha256 = str(old_info.get("sha256", "")).strip()
        except Exception:
            old_sha256 = ""

        existing_models = list(
            (OUTPUT_ROOT / dataset_name).glob("*/*/best_model.joblib")
        )

        if existing_models and old_sha256 and old_sha256 != current_sha256:
            raise RuntimeError(
                f"{dataset_name}: current CSV SHA256 differs from the CSV used by "
                "existing Run22 outputs. Refusing to RESUME old models on changed data. "
                "Rename/delete Run22_Run02_Strict_Full_outputs and rerun Run22 from scratch."
            )

    info_dir.mkdir(parents=True, exist_ok=True)

    data_info = {
        "dataset": dataset_name,
        "file": str(csv_path.resolve()),
        "sha256": current_sha256,
        "rows_read": int(len(df)),
        "columns_read": int(df.shape[1]),
        "model_features": int(len(FEATURES)),
        "targets": int(len(TARGETS)),
        "target_names": TARGETS,
        "missing_values": missing_values,
        "infinite_values": inf_values,
        "exact_duplicate_rows": duplicate_rows,
        "split_seed": SEED_MAIN,
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_fraction": float(len(train_idx) / len(df)),
        "test_fraction": float(len(test_idx) / len(df)),
        "cv_splits": CV_SPLITS,
    }
    save_json(info_dir / "data_info.json", data_info)
    pd.DataFrame([data_info]).to_csv(
        info_dir / "data_info.csv", index=False
    )

    split_df = pd.DataFrame({
        "Row_Index": all_idx,
        "Split": np.where(
            np.isin(all_idx, train_idx), "Train", "Test"
        ),
    })
    split_df.to_csv(info_dir / "split_indices.csv", index=False)

    (info_dir / "feature_names.txt").write_text(
        "\n".join(FEATURES) + "\n",
        encoding="utf-8"
    )
    (info_dir / "target_names.txt").write_text(
        "\n".join(TARGETS) + "\n",
        encoding="utf-8"
    )

    log("")
    log("=" * 72)
    log(f"DATASET: {dataset_name}")
    log(f"FILE: {csv_path.name}")
    log(f"Total rows read       : {len(df)}")
    log(f"Total columns read    : {df.shape[1]}")
    log(f"Input features        : {len(FEATURES)}")
    log(f"Targets               : {len(TARGETS)}")
    log(f"Target names          : {TARGETS}")
    log(f"Missing values        : {missing_values}")
    log(f"Infinite values       : {inf_values}")
    log(f"Exact duplicate rows  : {duplicate_rows}")
    log(f"Train rows            : {len(train_idx)}")
    log(f"Test rows             : {len(test_idx)}")
    log(f"Split seed            : {SEED_MAIN}")
    log(f"CV                    : {CV_SPLITS}-fold KFold on TRAIN only")
    log("=" * 72)

    return df, train_idx, test_idx


# =====================================================================
# 3. MODELS + HYPERPARAMETER SEARCH SPACES
# =====================================================================

def build_estimator(model_name, seed=SEED_MAIN):
    if model_name == "CatBoost":
        return CatBoostRegressor(
            loss_function="RMSE",
            random_seed=seed,
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
        )

    if model_name == "XGBoost":
        return XGBRegressor(
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
            verbosity=0,
        )

    if model_name == "LightGBM":
        return LGBMRegressor(
            objective="regression",
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
            subsample_freq=1,
        )

    if model_name == "RandomForest":
        return RandomForestRegressor(
            random_state=seed,
            n_jobs=1,
        )

    raise ValueError(f"Unknown model: {model_name}")


def search_space(model_name):
    if model_name == "CatBoost":
        return {
            "iterations": [300, 500, 800, 1200],
            "depth": [4, 5, 6, 7, 8, 10],
            "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.10],
            "l2_leaf_reg": [1, 3, 5, 7, 10],
            "random_strength": [0.0, 0.5, 1.0, 2.0],
            "bagging_temperature": [0.0, 0.5, 1.0, 2.0],
        }

    if model_name == "XGBoost":
        return {
            "n_estimators": [300, 500, 800, 1200],
            "max_depth": [3, 4, 5, 6, 8, 10],
            "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.10],
            "min_child_weight": [1, 2, 3, 5],
            "subsample": [0.70, 0.80, 0.90, 1.00],
            "colsample_bytree": [0.70, 0.80, 0.90, 1.00],
            "gamma": [0.0, 0.01, 0.05, 0.10],
            "reg_alpha": [0.0, 0.01, 0.10, 0.50],
            "reg_lambda": [1.0, 2.0, 5.0, 10.0],
        }

    if model_name == "LightGBM":
        return {
            "n_estimators": [300, 500, 800, 1200],
            "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.10],
            "num_leaves": [15, 31, 63, 127],
            "max_depth": [-1, 6, 10, 14, 18],
            "min_child_samples": [10, 20, 30, 50],
            "subsample": [0.70, 0.80, 0.90, 1.00],
            "colsample_bytree": [0.70, 0.80, 0.90, 1.00],
            "reg_alpha": [0.0, 0.01, 0.10, 0.50],
            "reg_lambda": [0.0, 1.0, 3.0, 5.0],
        }

    if model_name == "RandomForest":
        return {
            "n_estimators": [300, 500, 800, 1200],
            "max_depth": [None, 8, 12, 18, 24, 32],
            "min_samples_split": [2, 4, 6, 10],
            "min_samples_leaf": [1, 2, 3, 4],
            "max_features": ["sqrt", "log2", 0.5, 0.7, 1.0],
            "bootstrap": [True, False],
        }

    raise ValueError(model_name)


# =====================================================================
# 4. PLOTS
# =====================================================================

def save_actual_vs_predicted(y_true, y_pred, path, title):
    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    ax.scatter(y_true, y_pred, alpha=0.65, s=22)

    lo = min(float(np.min(y_true)), float(np.min(y_pred)))
    hi = max(float(np.max(y_true)), float(np.max(y_pred)))
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.2)

    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_residual_plot(y_true, y_pred, path, title):
    residual = np.asarray(y_true) - np.asarray(y_pred)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(y_pred, residual, alpha=0.65, s=22)
    ax.axhline(0, linestyle="--", linewidth=1.2)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual (Actual - Predicted)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# 5. ONE PRIMARY TASK
# =====================================================================

def run_one_task(
    dataset_name,
    model_name,
    target_name,
    df,
    train_idx,
    test_idx,
):
    task_dir = OUTPUT_ROOT / dataset_name / model_name / target_name
    task_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = task_dir / "metrics.csv"
    model_path = task_dir / "best_model.joblib"
    params_path = task_dir / "best_params.json"

    # Resume only when the key output artifacts all exist.
    if (
        RESUME
        and metrics_path.exists()
        and model_path.exists()
        and params_path.exists()
    ):
        row = pd.read_csv(metrics_path).iloc[0].to_dict()
        log(
            f"[RESUME] {dataset_name} | {model_name} | {target_name} "
            f"| CV_RMSE={float(row['CV_RMSE_Mean']):.6f} "
            f"| Test_R2={float(row['Test_R2']):.6f}"
        )
        return row

    X = df[FEATURES]
    y = df[target_name]

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()

    # NumPy y arrays avoid LightGBM 3.3.x + NumPy 2.x pandas-label issue.
    y_train = y.iloc[train_idx].to_numpy(dtype=np.float64, copy=True)
    y_test = y.iloc[test_idx].to_numpy(dtype=np.float64, copy=True)

    estimator = build_estimator(model_name, seed=SEED_MAIN)

    cv = KFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=SEED_MAIN,
    )

    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
    }

    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=search_space(model_name),
        n_iter=N_ITER_SEARCH,
        scoring=scoring,
        refit="rmse",
        cv=cv,
        random_state=SEED_MAIN,
        n_jobs=N_JOBS_SEARCH,
        return_train_score=True,
        error_score="raise",
        verbose=0,
    )

    log(
        f"[RUN] {dataset_name} | {model_name} | {target_name} "
        f"| train={len(train_idx)} | test={len(test_idx)}"
    )

    search.fit(X_train, y_train)

    best_idx = int(search.best_index_)
    best_model = search.best_estimator_

    # Save full CV search table, plus easy-to-read positive error columns.
    cv_df = pd.DataFrame(search.cv_results_)
    cv_df["CV_RMSE_Mean_Positive"] = -cv_df["mean_test_rmse"]
    cv_df["CV_MAE_Mean_Positive"] = -cv_df["mean_test_mae"]
    cv_df.to_csv(task_dir / "cv_results.csv", index=False)

    best_params = search.best_params_
    save_json(params_path, best_params)

    pred_train = best_model.predict(X_train)
    pred_test = best_model.predict(X_test)

    train_m = metrics_dict(y_train, pred_train)
    test_m = metrics_dict(y_test, pred_test)

    cv_rmse_mean = float(-cv_df.loc[best_idx, "mean_test_rmse"])
    cv_rmse_std = float(cv_df.loc[best_idx, "std_test_rmse"])
    cv_r2_mean = float(cv_df.loc[best_idx, "mean_test_r2"])
    cv_r2_std = float(cv_df.loc[best_idx, "std_test_r2"])
    cv_mae_mean = float(-cv_df.loc[best_idx, "mean_test_mae"])
    cv_mae_std = float(cv_df.loc[best_idx, "std_test_mae"])

    row = {
        "Dataset": dataset_name,
        "Model": model_name,
        "Target": target_name,

        "Rows_Total": int(len(df)),
        "Rows_Train": int(len(train_idx)),
        "Rows_Test": int(len(test_idx)),
        "Features": int(len(FEATURES)),
        "Split_Seed": SEED_MAIN,
        "CV_Splits": CV_SPLITS,

        "CV_RMSE_Mean": cv_rmse_mean,
        "CV_RMSE_Std": cv_rmse_std,
        "CV_R2_Mean": cv_r2_mean,
        "CV_R2_Std": cv_r2_std,
        "CV_MAE_Mean": cv_mae_mean,
        "CV_MAE_Std": cv_mae_std,

        "Train_R2": train_m["R2"],
        "Train_RMSE": train_m["RMSE"],
        "Train_MAE": train_m["MAE"],
        "Train_MSE": train_m["MSE"],

        "Test_R2": test_m["R2"],
        "Test_RMSE": test_m["RMSE"],
        "Test_MAE": test_m["MAE"],
        "Test_MSE": test_m["MSE"],

        "Selection_Primary_Metric": "CV_RMSE_Mean",
        "Test_Used_For_Selection": False,
    }

    pd.DataFrame([row]).to_csv(metrics_path, index=False)

    pred_df = pd.DataFrame({
        "Row_Index": test_idx,
        "Actual": y_test,
        "Predicted": pred_test,
        "Residual_ActualMinusPred": y_test - pred_test,
        "Absolute_Error": np.abs(y_test - pred_test),
    })
    pred_df.to_csv(task_dir / "test_predictions.csv", index=False)

    save_actual_vs_predicted(
        y_test,
        pred_test,
        task_dir / "actual_vs_predicted.png",
        f"{dataset_name} | {model_name} | {target_name}",
    )
    save_residual_plot(
        y_test,
        pred_test,
        task_dir / "residual_plot.png",
        f"{dataset_name} | {model_name} | {target_name}",
    )

    dump(best_model, model_path)

    log(
        f"[DONE] {dataset_name} | {model_name} | {target_name} "
        f"| CV_RMSE={cv_rmse_mean:.6f} "
        f"| CV_R2={cv_r2_mean:.6f} "
        f"| Test_R2={test_m['R2']:.6f} "
        f"| Test_RMSE={test_m['RMSE']:.6f}"
    )

    return row


# =====================================================================
# 6. PRIMARY 64 TASKS IN USER-REQUESTED ORDER
# =====================================================================

def run_primary(datasets_loaded):
    all_rows = []
    total_tasks = len(DATASETS) * len(MODELS) * len(TARGETS)
    task_counter = 0

    for d_idx, dataset_name in enumerate(DATASETS.keys(), start=1):
        df, train_idx, test_idx = datasets_loaded[dataset_name]

        log("")
        log("#" * 78)
        log(
            f"DATASET {d_idx}/{len(DATASETS)}: {dataset_name} "
            f"| rows={len(df)} | train={len(train_idx)} | test={len(test_idx)}"
        )
        log("#" * 78)

        dataset_rows = []

        # MODEL is outer loop: complete all four targets before next model.
        for m_idx, model_name in enumerate(MODELS, start=1):
            log("")
            log("=" * 72)
            log(
                f"MODEL {m_idx}/{len(MODELS)}: {model_name} "
                f"| DATASET: {dataset_name}"
            )
            log("=" * 72)

            model_rows = []

            for t_idx, target_name in enumerate(TARGETS, start=1):
                task_counter += 1
                log("")
                log(
                    f"Task {task_counter}/{total_tasks} "
                    f"| Target {t_idx}/{len(TARGETS)}: {target_name}"
                )

                row = run_one_task(
                    dataset_name=dataset_name,
                    model_name=model_name,
                    target_name=target_name,
                    df=df,
                    train_idx=train_idx,
                    test_idx=test_idx,
                )
                all_rows.append(row)
                dataset_rows.append(row)
                model_rows.append(row)

                # Running checkpoint table.
                pd.DataFrame(all_rows).to_csv(
                    OUTPUT_ROOT / "FINAL_SUMMARY" / "RUN22_ALL_TASKS_PROGRESS.csv",
                    index=False,
                )

            # One summary after this model completes all four targets.
            model_summary_path = (
                OUTPUT_ROOT
                / dataset_name
                / model_name
                / f"{model_name}_4Targets_Summary.csv"
            )
            pd.DataFrame(model_rows).to_csv(
                model_summary_path,
                index=False,
            )

            log(
                f"[MODEL COMPLETE] {dataset_name} | {model_name} "
                f"| 4 targets finished."
            )

        # Dataset-level model comparison.
        pd.DataFrame(dataset_rows).to_csv(
            OUTPUT_ROOT
            / dataset_name
            / f"{dataset_name}_AllModels_AllTargets.csv",
            index=False,
        )

    metrics = pd.DataFrame(all_rows)
    metrics.to_csv(
        OUTPUT_ROOT / "FINAL_SUMMARY" / "RUN22_ALL_64_TASKS_METRICS.csv",
        index=False,
    )
    return metrics


# =====================================================================
# 7. CV-BASED WINNER SELECTION
# =====================================================================

def select_winners_by_cv(metrics):
    """
    Winner selection rule:
    1) lowest CV_RMSE_Mean
    2) if tied, highest CV_R2_Mean
    3) if still tied, lowest CV_MAE_Mean

    TEST metrics are NOT used in the selection rule.
    """
    winners = []

    for dataset_name in DATASETS.keys():
        for target_name in TARGETS:
            sub = metrics[
                (metrics["Dataset"] == dataset_name)
                & (metrics["Target"] == target_name)
            ].copy()

            sub = sub.sort_values(
                by=["CV_RMSE_Mean", "CV_R2_Mean", "CV_MAE_Mean"],
                ascending=[True, False, True],
            )

            winner = sub.iloc[0].to_dict()
            winner["Winner_Selection_Rule"] = (
                "Lowest CV_RMSE_Mean; tie-break highest CV_R2_Mean; "
                "then lowest CV_MAE_Mean. Test metrics not used."
            )
            winners.append(winner)

    winners_df = pd.DataFrame(winners)

    winners_df.to_csv(
        OUTPUT_ROOT / "FINAL_SUMMARY" / "RUN22_WINNERS_BY_CV_RMSE.csv",
        index=False,
    )

    return winners_df


def make_overall_model_ranking(metrics):
    ranking = (
        metrics.groupby("Model", as_index=False)
        .agg(
            Mean_CV_R2=("CV_R2_Mean", "mean"),
            Std_CV_R2=("CV_R2_Mean", "std"),
            Mean_Test_R2=("Test_R2", "mean"),
            Std_Test_R2=("Test_R2", "std"),
        )
        .sort_values(
            by=["Mean_CV_R2", "Mean_Test_R2"],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )
    ranking["Rank_By_Mean_CV_R2"] = np.arange(1, len(ranking) + 1)

    ranking.to_csv(
        OUTPUT_ROOT / "FINAL_SUMMARY" / "RUN22_OVERALL_MODEL_RANKING.csv",
        index=False,
    )
    return ranking


# =====================================================================
# 8. OPTIONAL 10-SEED ROBUSTNESS FOR CV-SELECTED WINNERS
# =====================================================================

def build_estimator_with_best_params(model_name, params, seed):
    est = build_estimator(model_name, seed=seed)
    est.set_params(**params)

    # Reinforce single-thread behavior after set_params.
    if model_name == "CatBoost":
        est.set_params(
            random_seed=seed,
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
        )
    elif model_name == "XGBoost":
        est.set_params(
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
    elif model_name == "LightGBM":
        est.set_params(
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )
    elif model_name == "RandomForest":
        est.set_params(
            random_state=seed,
            n_jobs=1,
        )

    return est


def run_10seed_robustness(winners_df, datasets_loaded):
    all_path = OUTPUT_ROOT / "FINAL_SUMMARY" / "RUN22_ALL_10SEED_METRICS.csv"
    summary_path = OUTPUT_ROOT / "FINAL_SUMMARY" / "RUN22_10SEED_SUMMARY.csv"

    if RESUME and all_path.exists() and summary_path.exists():
        log("[RESUME] 10-seed robustness outputs already exist; reusing them.")
        return pd.read_csv(summary_path)

    all_seed_rows = []
    summary_rows = []

    for _, winner in winners_df.iterrows():
        dataset_name = winner["Dataset"]
        target_name = winner["Target"]
        model_name = winner["Model"]

        log("")
        log(
            f"[10-SEED] {dataset_name} | {target_name} "
            f"| CV-selected winner={model_name}"
        )

        df, _, _ = datasets_loaded[dataset_name]
        X = df[FEATURES]
        y = df[target_name]

        params_path = (
            OUTPUT_ROOT
            / dataset_name
            / model_name
            / target_name
            / "best_params.json"
        )
        with params_path.open("r", encoding="utf-8") as f:
            params = json.load(f)

        task_rows = []

        for seed in ROBUST_SEEDS:
            all_idx = np.arange(len(df))
            tr_idx, te_idx = train_test_split(
                all_idx,
                test_size=TEST_SIZE,
                random_state=seed,
                shuffle=True,
            )

            y_tr = y.iloc[tr_idx].to_numpy(dtype=np.float64, copy=True)
            y_te = y.iloc[te_idx].to_numpy(dtype=np.float64, copy=True)

            est = build_estimator_with_best_params(
                model_name=model_name,
                params=params,
                seed=seed,
            )
            est.fit(X.iloc[tr_idx], y_tr)
            pred = est.predict(X.iloc[te_idx])

            m = metrics_dict(y_te, pred)

            row = {
                "Dataset": dataset_name,
                "Target": target_name,
                "Model": model_name,
                "Seed": seed,
                "R2": m["R2"],
                "RMSE": m["RMSE"],
                "MAE": m["MAE"],
                "MSE": m["MSE"],
            }
            task_rows.append(row)
            all_seed_rows.append(row)

        task_df = pd.DataFrame(task_rows)

        out_dir = (
            OUTPUT_ROOT
            / "10_SEED_ROBUSTNESS"
            / dataset_name
            / target_name
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        task_df.to_csv(
            out_dir / f"{model_name}_10seed_metrics.csv",
            index=False,
        )

        summary_rows.append({
            "Dataset": dataset_name,
            "Target": target_name,
            "Model": model_name,
            "R2_Mean": float(task_df["R2"].mean()),
            "R2_Std": float(task_df["R2"].std(ddof=1)),
            "R2_Min": float(task_df["R2"].min()),
            "R2_Max": float(task_df["R2"].max()),
            "RMSE_Mean": float(task_df["RMSE"].mean()),
            "RMSE_Std": float(task_df["RMSE"].std(ddof=1)),
            "MAE_Mean": float(task_df["MAE"].mean()),
            "MAE_Std": float(task_df["MAE"].std(ddof=1)),
            "MSE_Mean": float(task_df["MSE"].mean()),
            "MSE_Std": float(task_df["MSE"].std(ddof=1)),
        })

    pd.DataFrame(all_seed_rows).to_csv(
        OUTPUT_ROOT / "FINAL_SUMMARY" / "RUN22_ALL_10SEED_METRICS.csv",
        index=False,
    )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        OUTPUT_ROOT / "FINAL_SUMMARY" / "RUN22_10SEED_SUMMARY.csv",
        index=False,
    )
    return summary_df


# =====================================================================
# 9. STRICT HELD-OUT TEST SHAP + PERMUTATION FOR CV-SELECTED WINNERS
# =====================================================================

def normalize_shap_array(values):
    arr = np.asarray(values, dtype=float)

    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    return arr


def extract_tree_shap_values(model, X_eval):
    """Tree SHAP with compatibility across SHAP versions."""
    explainer = shap.TreeExplainer(model)

    try:
        values = explainer.shap_values(
            X_eval,
            check_additivity=False,
        )
    except TypeError:
        values = explainer.shap_values(X_eval)

    if isinstance(values, list):
        if len(values) != 1:
            raise RuntimeError("Unexpected multi-output SHAP result.")
        values = values[0]

    values = normalize_shap_array(values)

    if values.shape != X_eval.shape:
        raise RuntimeError(
            f"SHAP shape mismatch: {values.shape} vs X={X_eval.shape}."
        )

    return values


def save_permutation_plot(summary_df, path, title):
    top = (
        summary_df
        .sort_values("Permutation_Mean_R2_Drop", ascending=False)
        .head(len(FEATURES))
        .sort_values("Permutation_Mean_R2_Drop", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(
        top["Feature"],
        top["Permutation_Mean_R2_Drop"],
        xerr=top["Permutation_Std_R2_Drop"],
    )
    ax.set_xlabel("Decrease in held-out test R² after permutation")
    ax.set_ylabel("Feature")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_winner_heldout_interpretation(winners_df, datasets_loaded):
    """
    For every Dataset x Target CV-selected winner:
      - load the exact fitted best_model.joblib
      - interpret ONLY the untouched 20% held-out test rows
      - compute BOTH SHAP and permutation importance
      - never refit and never use training rows for interpretation
    """
    if not SHAP_AVAILABLE:
        raise ImportError(
            "SHAP is required for strict held-out interpretation. "
            "Install it first, e.g. `pip install shap`."
        )

    root = OUTPUT_ROOT / "HELDOUT_INTERPRETATION"
    shap_root = root / "SHAP"
    perm_root = root / "PERMUTATION"
    shap_root.mkdir(parents=True, exist_ok=True)
    perm_root.mkdir(parents=True, exist_ok=True)

    all_shap_global = []
    all_perm_global = []
    verification_rows = []
    status_rows = []

    for _, winner in winners_df.iterrows():
        dataset_name = str(winner["Dataset"])
        target_name = str(winner["Target"])
        model_name = str(winner["Model"])

        shap_dir = shap_root / dataset_name / target_name / model_name
        perm_dir = perm_root / dataset_name / target_name / model_name
        shap_dir.mkdir(parents=True, exist_ok=True)
        perm_dir.mkdir(parents=True, exist_ok=True)

        shap_global_path = shap_dir / "heldout_SHAP_global_importance.csv"
        perm_path = perm_dir / "heldout_permutation_importance.csv"
        verify_path = shap_dir / "model_reload_verification.json"
        row_shap_path = shap_dir / "heldout_SHAP_values.csv"

        resume_ready = (
            RESUME
            and shap_global_path.exists()
            and perm_path.exists()
            and verify_path.exists()
            and ((not SAVE_ROW_LEVEL_SHAP) or row_shap_path.exists())
        )

        if resume_ready:
            sg = pd.read_csv(shap_global_path)
            pg = pd.read_csv(perm_path)
            with verify_path.open("r", encoding="utf-8") as f:
                vr = json.load(f)

            all_shap_global.append(sg)
            all_perm_global.append(pg)
            verification_rows.append(vr)
            status_rows.append({
                "Dataset": dataset_name,
                "Target": target_name,
                "Model": model_name,
                "Interpretation_Scope": "HeldOut_Test_20pct",
                "Status": "RESUMED_OK",
            })
            log(
                f"[INTERPRET RESUME] {dataset_name} | {target_name} | {model_name}"
            )
            continue

        df, _, test_idx = datasets_loaded[dataset_name]
        X_test = df[FEATURES].iloc[test_idx].copy()
        y_test = df[target_name].iloc[test_idx].to_numpy(
            dtype=np.float64,
            copy=True,
        )

        model_path = (
            OUTPUT_ROOT
            / dataset_name
            / model_name
            / target_name
            / "best_model.joblib"
        )
        if not model_path.exists():
            raise FileNotFoundError(f"Missing winner model: {model_path}")

        model = load(model_path)

        # Verify loaded model reproduces the originally saved held-out predictions.
        pred_loaded = np.asarray(model.predict(X_test), dtype=float)
        saved_pred_path = (
            OUTPUT_ROOT
            / dataset_name
            / model_name
            / target_name
            / "test_predictions.csv"
        )
        saved = pd.read_csv(saved_pred_path)
        saved = saved.set_index("Row_Index").loc[test_idx].reset_index()
        saved_pred = saved["Predicted"].to_numpy(dtype=float)
        max_abs_diff = float(np.max(np.abs(pred_loaded - saved_pred)))

        verification = {
            "Dataset": dataset_name,
            "Target": target_name,
            "Model": model_name,
            "HeldOut_Test_Rows": int(len(test_idx)),
            "Max_Abs_Prediction_Diff_After_Load": max_abs_diff,
            "Verified": bool(max_abs_diff <= MODEL_RELOAD_ATOL),
        }
        save_json(verify_path, verification)
        verification_rows.append(verification)

        if max_abs_diff > MODEL_RELOAD_ATOL:
            raise RuntimeError(
                f"Reloaded model does not reproduce saved test predictions: "
                f"{dataset_name}/{target_name}/{model_name}; max diff={max_abs_diff}; "
                f"allowed atol={MODEL_RELOAD_ATOL}"
            )

        if max_abs_diff > 1e-8:
            log(
                f"[RELOAD TOLERANCE OK] {dataset_name} | {target_name} | {model_name} "
                f"| max diff={max_abs_diff:.3e} <= atol={MODEL_RELOAD_ATOL:.1e}"
            )

        # Deterministic held-out SHAP sample. By default use ALL test rows.
        if (
            SHAP_MAX_ROWS_PER_TEST is None
            or len(X_test) <= SHAP_MAX_ROWS_PER_TEST
        ):
            X_shap = X_test.copy()
        else:
            X_shap = X_test.sample(
                n=int(SHAP_MAX_ROWS_PER_TEST),
                random_state=SEED_MAIN,
            ).sort_index()

        log(
            f"[HELD-OUT SHAP] {dataset_name} | {target_name} | {model_name} "
            f"| rows={len(X_shap)}"
        )
        shap_values = extract_tree_shap_values(model, X_shap)

        mean_abs = np.abs(shap_values).mean(axis=0)
        mean_signed = shap_values.mean(axis=0)
        shap_global = pd.DataFrame({
            "Dataset": dataset_name,
            "Target": target_name,
            "Model": model_name,
            "Feature": FEATURES,
            "Mean_Abs_SHAP": mean_abs,
            "Mean_SHAP": mean_signed,
        }).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
        shap_global["Rank"] = np.arange(1, len(shap_global) + 1)
        shap_global.to_csv(shap_global_path, index=False)
        all_shap_global.append(shap_global)

        if SAVE_ROW_LEVEL_SHAP:
            shap_rows = pd.DataFrame(
                shap_values,
                columns=FEATURES,
                index=X_shap.index,
            )
            shap_rows.insert(0, "Row_Index", shap_rows.index.astype(int))
            shap_rows.reset_index(drop=True).to_csv(row_shap_path, index=False)

        plt.figure(figsize=(9, 7))
        shap.summary_plot(
            shap_values,
            X_shap,
            show=False,
            max_display=len(FEATURES),
        )
        plt.tight_layout()
        plt.savefig(
            shap_dir / "heldout_SHAP_beeswarm.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        plt.figure(figsize=(9, 7))
        shap.summary_plot(
            shap_values,
            X_shap,
            plot_type="bar",
            show=False,
            max_display=len(FEATURES),
        )
        plt.tight_layout()
        plt.savefig(
            shap_dir / "heldout_SHAP_bar.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # Permutation importance uses the FULL untouched held-out test set.
        log(
            f"[HELD-OUT PERM] {dataset_name} | {target_name} | {model_name} "
            f"| rows={len(X_test)} | repeats={PERM_REPEATS}"
        )
        perm = permutation_importance(
            model,
            X_test,
            y_test,
            scoring="r2",
            n_repeats=PERM_REPEATS,
            random_state=SEED_MAIN,
            n_jobs=1,
        )

        perm_df = pd.DataFrame({
            "Dataset": dataset_name,
            "Target": target_name,
            "Model": model_name,
            "Feature": FEATURES,
            "Permutation_Mean_R2_Drop": perm.importances_mean,
            "Permutation_Std_R2_Drop": perm.importances_std,
        }).sort_values(
            "Permutation_Mean_R2_Drop",
            ascending=False,
        ).reset_index(drop=True)
        perm_df["Rank"] = np.arange(1, len(perm_df) + 1)
        perm_df.to_csv(perm_path, index=False)
        all_perm_global.append(perm_df)

        save_permutation_plot(
            perm_df,
            perm_dir / "heldout_permutation_importance.png",
            f"{dataset_name} | {target_name} | {model_name} | held-out test",
        )

        status_rows.append({
            "Dataset": dataset_name,
            "Target": target_name,
            "Model": model_name,
            "Interpretation_Scope": "HeldOut_Test_20pct",
            "SHAP_Rows": int(len(X_shap)),
            "Permutation_Rows": int(len(X_test)),
            "Permutation_Repeats": int(PERM_REPEATS),
            "Status": "OK",
        })

        log(
            f"[INTERPRET OK] {dataset_name} | {target_name} | {model_name} "
            f"| reload diff={max_abs_diff:.3e}"
        )

    pd.concat(all_shap_global, ignore_index=True).to_csv(
        root / "RUN22_ALL_WINNERS_HELDOUT_SHAP_GLOBAL.csv",
        index=False,
    )
    pd.concat(all_perm_global, ignore_index=True).to_csv(
        root / "RUN22_ALL_WINNERS_HELDOUT_PERMUTATION.csv",
        index=False,
    )
    pd.DataFrame(verification_rows).to_csv(
        root / "RUN22_WINNER_MODEL_RELOAD_VERIFICATION.csv",
        index=False,
    )
    status_df = pd.DataFrame(status_rows)
    status_df.to_csv(
        OUTPUT_ROOT / "FINAL_SUMMARY" / "RUN22_HELDOUT_INTERPRETATION_STATUS.csv",
        index=False,
    )

    return status_df


# =====================================================================
# 10. FINAL PAPER-STYLE SUMMARY
# =====================================================================

def make_final_paper_summary(winners_df, robustness_df=None):
    final_df = winners_df.copy()

    if robustness_df is not None and not robustness_df.empty:
        merge_cols = [
            "Dataset", "Target", "Model",
            "R2_Mean", "R2_Std", "R2_Min", "R2_Max",
            "RMSE_Mean", "RMSE_Std",
            "MAE_Mean", "MAE_Std",
            "MSE_Mean", "MSE_Std",
        ]
        final_df = final_df.merge(
            robustness_df[merge_cols],
            on=["Dataset", "Target", "Model"],
            how="left",
        )

    final_df.to_csv(
        OUTPUT_ROOT / "FINAL_SUMMARY" / "RUN22_FINAL_PAPER_SUMMARY.csv",
        index=False,
    )
    return final_df


# =====================================================================
# 11. MAIN
# =====================================================================

def main():
    make_dirs()

    # Start a new internal log only when the root does not yet exist meaningfully.
    log("")
    log("=" * 80)
    log("SCAPS-ML RUN22 STRICT")
    log("=" * 80)
    log(f"Started at: {now_text()}")
    log(f"Working directory: {ROOT}")
    log(f"Output directory : {OUTPUT_ROOT}")
    log(f"SHAP available   : {SHAP_AVAILABLE}")
    log("Interpretation   : held-out 20% test SHAP + permutation")
    log(
        "Strict winner rule: lowest training-side CV_RMSE_Mean; "
        "test set is NOT used for winner selection."
    )

    save_environment_and_config()

    # Load and validate all datasets before training anything.
    datasets_loaded = {}

    for dataset_name, csv_path in DATASETS.items():
        df, train_idx, test_idx = load_and_validate_dataset(
            dataset_name,
            csv_path,
        )
        datasets_loaded[dataset_name] = (
            df,
            train_idx,
            test_idx,
        )

    # Primary 64 tasks.
    metrics = run_primary(datasets_loaded)

    # CV-only winner selection.
    winners_df = select_winners_by_cv(metrics)

    # Overall model ranking: descriptive.
    ranking_df = make_overall_model_ranking(metrics)

    # Optional post-analysis.
    robustness_df = None
    if RUN_10SEED:
        robustness_summary_path = (
            OUTPUT_ROOT / "FINAL_SUMMARY" / "RUN22_10SEED_SUMMARY.csv"
        )
        robustness_all_path = (
            OUTPUT_ROOT / "FINAL_SUMMARY" / "RUN22_ALL_10SEED_METRICS.csv"
        )
        if (
            RESUME
            and robustness_summary_path.exists()
            and robustness_all_path.exists()
        ):
            robustness_df = pd.read_csv(robustness_summary_path)
            log("[10-SEED RESUME] Existing complete 10-seed outputs reused.")
        else:
            robustness_df = run_10seed_robustness(
                winners_df,
                datasets_loaded,
            )

    if RUN_HELDOUT_INTERPRETATION:
        run_winner_heldout_interpretation(
            winners_df,
            datasets_loaded,
        )

    final_df = make_final_paper_summary(
        winners_df,
        robustness_df,
    )

    log("")
    log("=" * 80)
    log("RUN22 COMPLETE")
    log("=" * 80)

    log("")
    log("CV-selected winners:")
    display_cols = [
        "Dataset",
        "Target",
        "Model",
        "CV_RMSE_Mean",
        "CV_R2_Mean",
        "Test_R2",
        "Test_RMSE",
        "Test_MAE",
    ]
    log(final_df[display_cols].to_string(index=False))

    # ---------------------------------------------------------
    # Compact winner summary for quick terminal review
    # ---------------------------------------------------------
    winner_summary = final_df[
        [
            "Dataset",
            "Target",
            "Model",
            "CV_R2_Mean",
            "Test_R2",
            "Test_RMSE",
        ]
    ].copy()

    winner_summary = winner_summary.rename(
        columns={
            "Model": "Winner",
            "CV_R2_Mean": "CV_R2",
        }
    )

    # Keep dataset/target order consistent with the experiment definition.
    dataset_order = {name: i for i, name in enumerate(DATASETS.keys())}
    target_order = {name: i for i, name in enumerate(TARGETS)}

    winner_summary["_Dataset_Order"] = winner_summary["Dataset"].map(dataset_order)
    winner_summary["_Target_Order"] = winner_summary["Target"].map(target_order)

    winner_summary = (
        winner_summary
        .sort_values(["_Dataset_Order", "_Target_Order"])
        .drop(columns=["_Dataset_Order", "_Target_Order"])
        .reset_index(drop=True)
    )

    # Also save the compact table as a CSV.
    winner_summary.to_csv(
        OUTPUT_ROOT / "FINAL_SUMMARY" / "RUN22_WINNER_SUMMARY_COMPACT.csv",
        index=False,
    )

    log("")
    log("=" * 80)
    log("WINNER SUMMARY")
    log("=" * 80)
    log(
        winner_summary.to_string(
            index=False,
            formatters={
                "CV_R2": lambda x: f"{x:.6f}",
                "Test_R2": lambda x: f"{x:.6f}",
                "Test_RMSE": lambda x: f"{x:.6f}",
            },
        )
    )

    log("")
    log("Overall model ranking by mean CV R2:")
    log(ranking_df.to_string(index=False))

    log("")
    log(f"All outputs saved to: {OUTPUT_ROOT}")
    log(f"Finished at: {now_text()}")


if __name__ == "__main__":
    main()
