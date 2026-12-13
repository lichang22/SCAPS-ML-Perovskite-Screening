#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run24_Strict_UnseenMaterial_Paper_Final.py
===========================================

论文最终版：严格 unseen-material（absorber-level）机器学习流程。

只需要一个输入文件：
    SCAPS_ML_Master_Dataset_v1.csv

不再依赖 Run03B 的任何输出文件。

核心设计
--------
1) 输入特征：
       Raw24 + Abs_Family one-hot = 27 features
   不使用任何派生输入特征。

2) 不作为模型输入：
       Abs_Material_ID / ETL_Material_ID / HTL_Material_ID / ParamSet_ID

3) Outer 5-fold：
   - 由本脚本直接根据 Abs_Material_ID + Sample_Count 构造；
   - 构造逻辑与原 Run03B Original 完全一致；
   - 不使用 Voc/Jsc/FF/PCE；
   - 75 个 absorber -> 每折 15 个 absorber；
   - 同一个 absorber 永远只属于一个 outer fold。

4) Inner tuning：
   - 每个 outer-train 内按 Abs_Material_ID 做 GroupKFold(n_splits=3)；
   - 四模型全部调参；
   - Voc/Jsc/PCE: 30 次随机搜索；
   - FF: 40 次随机搜索。

5) Material-balanced training：
   每个 outer-train absorber 获得相同 TOTAL fit weight：

       row_weight_m = N_train / (N_materials * n_m)

   权重只依赖每种 absorber 的样本数，不使用 target。

6) Models：
       CatBoost
       XGBoost
       LightGBM
       RandomForest

7) Targets：
       Voc
       Jsc
       FF
       PCE

8) Winner：
   每个 target 按 pooled OOF R2 最高选择；
   tie-break：更低 RMSE_OOF -> 更低 MAE_OOF。

9) Final interpretation：
   - 保存每个 outer fold 真正用于预测的 best_estimator_；
   - final winner 的 SHAP 只解释该 fold 的 held-out absorber；
   - permutation importance 只在该 fold 的 held-out absorber 上计算；
   - 不重新拟合用于解释的模型。

10) Resume：
   - 每个 Target x Model x OuterFold 单独 checkpoint；
   - Master 数据文件变化时拒绝复用旧模型。

输出目录：
    Run24_Strict_UnseenMaterial_Paper_Final_outputs/

运行：
    python3 -u Run24_Strict_UnseenMaterial_Paper_Final.py
"""

from __future__ import annotations

# ============================================================
# CPU / thread limits BEFORE NumPy/sklearn imports
# ============================================================
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import hashlib
import importlib.util
import json
import platform
import shutil
import sys
import time
import warnings
from importlib import metadata
from pathlib import Path
from typing import Tuple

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

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV


# ============================================================
# 0. CONFIG
# ============================================================

MASTER_PATH = Path("SCAPS_ML_Master_Dataset_v1.csv")

OUTPUT_DIR = Path("Run24_Strict_UnseenMaterial_Paper_Final_outputs")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
ALL_MODEL_DIR = OUTPUT_DIR / "models" / "all_outer_tasks"
FINAL_MODEL_DIR = OUTPUT_DIR / "models" / "final_winners"
SHAP_DIR = OUTPUT_DIR / "SHAP"
PERM_DIR = OUTPUT_DIR / "Permutation"
INTERPRETATION_DIR = OUTPUT_DIR / "Interpretation"

RANDOM_STATE = 42
OUTER_FOLDS = 5
INNER_FOLDS = 3

N_JOBS_SEARCH = 6
MODEL_THREADS = 1

PERM_REPEATS = 10
SHAP_MAX_ROWS_PER_FOLD = None
SAVE_ROW_LEVEL_SHAP = True

# Serialization verification only. Does not affect metrics or predictions.
MODEL_RELOAD_ATOL = 1e-5

RESUME = True

TARGETS = ["Voc", "Jsc", "FF", "PCE"]

SEARCH_N_ITER_BY_TARGET = {
    "Voc": 30,
    "Jsc": 30,
    "FF": 40,
    "PCE": 30,
}

MODEL_ORDER = [
    "CatBoost",
    "XGBoost",
    "LightGBM",
    "RandomForest",
]

FAMILY_COL = "Abs_Family"
MATERIAL_COL = "Abs_Material_ID"
FAMILY_CATEGORIES = ["A3BX", "A3BX3", "ABX3"]

RAW24 = [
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


# ============================================================
# 1. SEARCH SPACES
# ============================================================

CAT_SEARCH = {
    "iterations": [400, 600, 800, 1000, 1300, 1600],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.10],
    "depth": [4, 5, 6, 7, 8, 10],
    "l2_leaf_reg": [1, 3, 5, 7, 10, 15, 20],
    "random_strength": [0.0, 0.2, 0.5, 1.0, 2.0],
    "bagging_temperature": [0.0, 0.2, 0.5, 1.0, 2.0],
}

XGB_SEARCH = {
    "n_estimators": [300, 500, 700, 1000, 1300, 1600],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.10],
    "max_depth": [2, 3, 4, 5, 6, 8],
    "min_child_weight": [1, 2, 4, 6, 10],
    "subsample": [0.65, 0.75, 0.85, 0.95, 1.0],
    "colsample_bytree": [0.65, 0.75, 0.85, 0.95, 1.0],
    "gamma": [0.0, 0.01, 0.05, 0.10, 0.30],
    "reg_alpha": [0.0, 0.001, 0.01, 0.10, 0.50, 1.0],
    "reg_lambda": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
}

LGBM_SEARCH = {
    "n_estimators": [300, 500, 700, 1000, 1300, 1600],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.10],
    "num_leaves": [15, 23, 31, 47, 63, 95, 127],
    "max_depth": [-1, 4, 6, 8, 10, 12, 16],
    "min_child_samples": [10, 15, 20, 30, 50, 80],
    "subsample": [0.65, 0.75, 0.85, 0.95, 1.0],
    "colsample_bytree": [0.65, 0.75, 0.85, 0.95, 1.0],
    "reg_alpha": [0.0, 0.001, 0.01, 0.10, 0.50, 1.0],
    "reg_lambda": [0.0, 0.01, 0.10, 0.50, 1.0, 3.0, 5.0, 10.0],
}

RF_SEARCH = {
    "n_estimators": [400, 600, 800, 1000, 1200],
    "max_depth": [None, 10, 16, 24, 32, 40],
    "min_samples_split": [2, 4, 6, 10],
    "min_samples_leaf": [1, 2, 3, 5],
    "max_features": ["sqrt", 0.5, 0.7, 0.85, 1.0],
    "bootstrap": [True, False],
}


# ============================================================
# 2. HELPERS
# ============================================================

def now_text():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def package_version(name):
    try:
        return metadata.version(name)
    except Exception:
        return "unknown"


def file_sha256(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def json_safe(obj):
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


def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mse)),
    }


def make_dirs():
    for d in [
        OUTPUT_DIR,
        CHECKPOINT_DIR,
        ALL_MODEL_DIR,
        FINAL_MODEL_DIR,
        SHAP_DIR,
        PERM_DIR,
        INTERPRETATION_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def preflight():
    if not MASTER_PATH.exists():
        raise FileNotFoundError(f"Missing: {MASTER_PATH.resolve()}")

    if importlib.util.find_spec("shap") is None:
        raise ImportError(
            "Package 'shap' is required. Install with: pip install shap"
        )

    current_sha = file_sha256(MASTER_PATH)
    fingerprint_path = OUTPUT_DIR / "Run24_Master_Fingerprint.json"

    if RESUME and fingerprint_path.exists():
        old = json.loads(fingerprint_path.read_text(encoding="utf-8"))
        old_sha = str(old.get("sha256", "")).strip()
        existing_models = list(ALL_MODEL_DIR.glob("*.joblib"))
        if existing_models and old_sha and old_sha != current_sha:
            raise RuntimeError(
                "Master CSV changed after existing Run24 models were created. "
                "Rename/delete Run24_Strict_UnseenMaterial_Paper_Final_outputs "
                "and rerun from scratch."
            )

    save_json(
        fingerprint_path,
        {
            "master": str(MASTER_PATH.resolve()),
            "sha256": current_sha,
            "checked_at": now_text(),
        },
    )


# ============================================================
# 3. DATA VALIDATION + FEATURES
# ============================================================

def validate_master(master):
    required = RAW24 + TARGETS + [FAMILY_COL, MATERIAL_COL]
    missing = [c for c in required if c not in master.columns]
    if missing:
        raise ValueError(f"Master missing required columns: {missing}")

    for c in RAW24 + TARGETS:
        x = pd.to_numeric(master[c], errors="coerce")
        if x.isna().any():
            raise ValueError(f"{c} has missing/non-numeric values.")
        if not np.isfinite(x.to_numpy(dtype=float)).all():
            raise ValueError(f"{c} contains Inf/-Inf.")

    if master[MATERIAL_COL].isna().any():
        raise ValueError(f"{MATERIAL_COL} has missing values.")
    if master[FAMILY_COL].isna().any():
        raise ValueError(f"{FAMILY_COL} has missing values.")

    families = set(master[FAMILY_COL].astype(str).str.strip().unique())
    unknown = families - set(FAMILY_CATEGORIES)
    if unknown:
        raise ValueError(f"Unknown Abs_Family values: {sorted(unknown)}")

    bad = master.groupby(MATERIAL_COL)[FAMILY_COL].nunique()
    if (bad > 1).any():
        raise ValueError("One absorber material maps to multiple families.")

    dup = int(master.duplicated(RAW24, keep=False).sum())
    if dup:
        raise ValueError(
            f"Master contains {dup} rows belonging to duplicated Raw24 inputs."
        )

    n_materials = int(master[MATERIAL_COL].nunique())
    if n_materials % OUTER_FOLDS != 0:
        raise ValueError(
            f"{n_materials} absorber materials cannot be evenly divided into "
            f"{OUTER_FOLDS} outer folds."
        )


def build_features(master):
    X_num = master[RAW24].astype(float).reset_index(drop=True)

    family = pd.Categorical(
        master[FAMILY_COL].astype(str).str.strip(),
        categories=FAMILY_CATEGORIES,
        ordered=False,
    )
    family_df = pd.get_dummies(
        family,
        prefix=FAMILY_COL,
        dtype=np.int8,
    )
    expected = [f"{FAMILY_COL}_{x}" for x in FAMILY_CATEGORIES]
    family_df = family_df.reindex(
        columns=expected,
        fill_value=0,
    ).reset_index(drop=True)

    X = pd.concat([X_num, family_df], axis=1)

    if X.shape[1] != 27:
        raise RuntimeError(f"Expected 27 features, got {X.shape[1]}.")

    return X


# ============================================================
# 4. INTERNAL FROZEN ORIGINAL OUTER FOLD CONSTRUCTION
# ============================================================

def build_material_table(master):
    rows = []

    for material_id, d in master.groupby(MATERIAL_COL, sort=False):
        fam = d[FAMILY_COL].astype(str).str.strip().unique()

        if len(fam) != 1:
            raise ValueError(f"{material_id} maps to multiple families: {fam}")

        rows.append({
            MATERIAL_COL: str(material_id),
            "Family": fam[0],
            "Sample_Count": int(len(d)),
        })

    return pd.DataFrame(rows)


def make_original_fold_map(material_table):
    """
    Same target-free Original fold construction used in Run03B:
    - uses Sample_Count only;
    - deterministic SHA256 tie-break;
    - equal number of absorber materials per fold;
    - does not inspect Voc/Jsc/FF/PCE.
    """
    mt = material_table.copy()

    if len(mt) % OUTER_FOLDS != 0:
        raise ValueError(
            f"{len(mt)} absorber materials cannot be evenly divided into "
            f"{OUTER_FOLDS} folds."
        )

    mt["TieHash"] = mt[MATERIAL_COL].map(
        lambda x: hashlib.sha256(
            f"{RANDOM_STATE}|original|{x}".encode("utf-8")
        ).hexdigest()
    )

    mt = mt.sort_values(
        ["Sample_Count", "TieHash"],
        ascending=[False, True],
    ).reset_index(drop=True)

    capacity = len(mt) // OUTER_FOLDS
    load = {f: 0 for f in range(1, OUTER_FOLDS + 1)}
    count = {f: 0 for f in range(1, OUTER_FOLDS + 1)}

    assignments = []

    for _, r in mt.iterrows():
        eligible = [
            f for f in range(1, OUTER_FOLDS + 1)
            if count[f] < capacity
        ]

        fold = min(
            eligible,
            key=lambda f: (load[f], count[f], f),
        )

        assignments.append({
            MATERIAL_COL: str(r[MATERIAL_COL]),
            "Family": str(r["Family"]),
            "Sample_Count": int(r["Sample_Count"]),
            "Fold": int(fold),
        })

        load[fold] += int(r["Sample_Count"])
        count[fold] += 1

    out = (
        pd.DataFrame(assignments)
        .sort_values(["Fold", "Family", MATERIAL_COL])
        .reset_index(drop=True)
    )

    # Hard checks.
    mats_per_fold = out.groupby("Fold")[MATERIAL_COL].nunique()
    if not (mats_per_fold == capacity).all():
        raise RuntimeError("Outer fold material counts are not equal.")

    return out


def expand_fold_map(master, fold_map):
    lookup = (
        fold_map
        .drop_duplicates(MATERIAL_COL)
        .set_index(MATERIAL_COL)["Fold"]
    )

    folds = master[MATERIAL_COL].astype(str).map(lookup)

    if folds.isna().any():
        missing = (
            master.loc[folds.isna(), MATERIAL_COL]
            .astype(str)
            .unique()
            .tolist()
        )
        raise ValueError(f"Fold map missing materials: {missing[:10]}")

    check = (
        pd.DataFrame({
            MATERIAL_COL: master[MATERIAL_COL].astype(str),
            "Fold": folds,
        })
        .groupby(MATERIAL_COL)["Fold"]
        .nunique()
    )

    if (check > 1).any():
        raise RuntimeError("Material leakage detected.")

    return folds.astype(int).reset_index(drop=True)


def save_fold_report(master, folds):
    tmp = pd.DataFrame({
        "Fold": folds,
        MATERIAL_COL: master[MATERIAL_COL].astype(str),
        FAMILY_COL: master[FAMILY_COL].astype(str).str.strip(),
    })

    rows = []
    for fold, d in tmp.groupby("Fold"):
        row = {
            "Fold": int(fold),
            "Samples": int(len(d)),
            "Materials": int(d[MATERIAL_COL].nunique()),
        }
        for fam in FAMILY_CATEGORIES:
            fm = d[FAMILY_COL].eq(fam)
            row[f"Materials_{fam}"] = int(
                d.loc[fm, MATERIAL_COL].nunique()
            )
            row[f"Samples_{fam}"] = int(fm.sum())
        rows.append(row)

    report = pd.DataFrame(rows)
    report.to_csv(
        OUTPUT_DIR / "Run24_Outer_Fold_Report.csv",
        index=False,
    )
    return report


# ============================================================
# 5. MODELS
# ============================================================

def build_models():
    from catboost import CatBoostRegressor
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor

    models = {
        "CatBoost": CatBoostRegressor(
            loss_function="RMSE",
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
            thread_count=MODEL_THREADS,
        ),
        "XGBoost": XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=RANDOM_STATE,
            n_jobs=MODEL_THREADS,
            tree_method="hist",
            verbosity=0,
        ),
        "LightGBM": LGBMRegressor(
            objective="regression",
            random_state=RANDOM_STATE,
            n_jobs=MODEL_THREADS,
            verbosity=-1,
            subsample_freq=1,
        ),
        "RandomForest": RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=MODEL_THREADS,
        ),
    }

    spaces = {
        "CatBoost": CAT_SEARCH,
        "XGBoost": XGB_SEARCH,
        "LightGBM": LGBM_SEARCH,
        "RandomForest": RF_SEARCH,
    }

    return (
        {k: models[k] for k in MODEL_ORDER},
        {k: spaces[k] for k in MODEL_ORDER},
    )


# ============================================================
# 6. MATERIAL-BALANCED WEIGHTS
# ============================================================

def make_material_balanced_weights(material_ids) -> Tuple[np.ndarray, pd.DataFrame]:
    s = material_ids.astype(str).reset_index(drop=True)
    counts = s.value_counts()

    n_rows = int(len(s))
    n_materials = int(counts.size)
    target_total_weight = n_rows / n_materials

    weight_map = {
        mat: target_total_weight / int(n)
        for mat, n in counts.items()
    }

    weights = s.map(weight_map).to_numpy(dtype=float)

    audit = pd.DataFrame([
        {
            MATERIAL_COL: str(mat),
            "Rows_In_OuterTrain": int(n),
            "Per_Row_Weight": float(weight_map[mat]),
            "Total_Material_Weight": float(weight_map[mat] * int(n)),
        }
        for mat, n in counts.items()
    ])

    if not np.isclose(weights.mean(), 1.0, atol=1e-10):
        raise RuntimeError(
            f"Mean sample weight={weights.mean()}, expected 1."
        )

    spread = (
        audit["Total_Material_Weight"].max()
        - audit["Total_Material_Weight"].min()
    )

    if spread > 1e-8:
        raise RuntimeError("Material total weights are not equal.")

    return weights, audit


# ============================================================
# 7. INNER TUNING
# ============================================================

def tune_weighted_model(
    model_name,
    target,
    outer_fold,
    estimator,
    search_space,
    X_train,
    y_train,
    groups_train,
    sample_weight_train,
):
    n_groups = pd.Series(groups_train).nunique()
    n_inner = min(INNER_FOLDS, int(n_groups))

    if n_inner < 2:
        raise ValueError("Not enough material groups for inner CV.")

    inner_cv = GroupKFold(n_splits=n_inner)

    target_idx = TARGETS.index(target)
    model_idx = MODEL_ORDER.index(model_name)

    search_seed = (
        RANDOM_STATE
        + 1000 * target_idx
        + 100 * model_idx
        + int(outer_fold)
    )

    n_iter = int(SEARCH_N_ITER_BY_TARGET[target])

    search = RandomizedSearchCV(
        estimator=clone(estimator),
        param_distributions=search_space,
        n_iter=n_iter,
        scoring="neg_mean_squared_error",
        cv=inner_cv,
        refit=True,
        random_state=search_seed,
        n_jobs=N_JOBS_SEARCH,
        verbose=0,
        return_train_score=False,
        error_score="raise",
    )

    y_np = y_train.to_numpy(dtype=np.float64, copy=True)

    # Weights affect fitting only; validation scoring remains unweighted.
    search.fit(
        X_train,
        y_np,
        groups=groups_train,
        sample_weight=sample_weight_train,
    )

    inner_rmse = float(np.sqrt(-search.best_score_))

    return (
        search.best_estimator_,
        search.best_params_,
        inner_rmse,
        n_inner,
        n_iter,
        search_seed,
    )


# ============================================================
# 8. CHECKPOINTS + ONE OUTER TASK
# ============================================================

def slug(target, model_name, fold):
    return f"Run24__{target}__{model_name}__fold{fold}"


def checkpoint_paths(target, model_name, fold):
    base = CHECKPOINT_DIR / slug(target, model_name, fold)
    model_path = ALL_MODEL_DIR / (slug(target, model_name, fold) + ".joblib")

    return {
        "metric": base.with_suffix(".metrics.json"),
        "params": base.with_suffix(".params.json"),
        "pred": base.with_suffix(".predictions.csv"),
        "weights": base.with_suffix(".weight_audit.csv"),
        "model": model_path,
    }


def run_outer_task(
    master,
    X,
    folds,
    target,
    model_name,
    estimator,
    search_space,
    outer_fold,
):
    paths = checkpoint_paths(target, model_name, outer_fold)

    if (
        RESUME
        and paths["metric"].exists()
        and paths["params"].exists()
        and paths["pred"].exists()
        and paths["weights"].exists()
        and paths["model"].exists()
    ):
        metric_row = json.loads(paths["metric"].read_text(encoding="utf-8"))
        param_row = json.loads(paths["params"].read_text(encoding="utf-8"))
        pred_df = pd.read_csv(paths["pred"])
        weight_audit = pd.read_csv(paths["weights"])

        print(
            f"[RESUME] [{target:>3}] {model_name:<12} fold={outer_fold} "
            f"R2={float(metric_row['R2']):.4f} "
            f"RMSE={float(metric_row['RMSE']):.4f}"
        )

        return metric_row, param_row, pred_df, weight_audit

    val_mask = (folds == outer_fold).to_numpy()
    train_mask = ~val_mask

    train_materials = (
        master.loc[train_mask, MATERIAL_COL]
        .astype(str)
        .reset_index(drop=True)
    )

    val_materials = set(
        master.loc[val_mask, MATERIAL_COL].astype(str)
    )

    overlap = set(train_materials) & val_materials
    if overlap:
        raise RuntimeError(
            f"Outer material leakage: {sorted(overlap)[:10]}"
        )

    weights, weight_audit = make_material_balanced_weights(train_materials)

    weight_audit.insert(0, "Outer_Fold", int(outer_fold))
    weight_audit.insert(0, "Target", target)
    weight_audit.insert(0, "Model", model_name)

    y = master[target].astype(float)

    t0 = time.perf_counter()

    (
        best_model,
        best_params,
        inner_rmse,
        n_inner,
        n_iter,
        search_seed,
    ) = tune_weighted_model(
        model_name=model_name,
        target=target,
        outer_fold=outer_fold,
        estimator=estimator,
        search_space=search_space,
        X_train=X.loc[train_mask],
        y_train=y.loc[train_mask],
        groups_train=train_materials.to_numpy(),
        sample_weight_train=weights,
    )

    pred = np.asarray(
        best_model.predict(X.loc[val_mask]),
        dtype=float,
    )

    elapsed = time.perf_counter() - t0

    m = calc_metrics(
        y.loc[val_mask].to_numpy(dtype=float),
        pred,
    )

    metric_row = {
        "Training": "MaterialBalancedWeight",
        "Model": model_name,
        "Target": target,
        "Outer_Fold": int(outer_fold),
        "Train_n": int(train_mask.sum()),
        "Validation_n": int(val_mask.sum()),
        "Train_Materials": int(train_materials.nunique()),
        "Validation_Materials": int(len(val_materials)),
        "Inner_Folds": int(n_inner),
        "Search_N_Iter": int(n_iter),
        "Search_Seed": int(search_seed),
        "Inner_Best_RMSE": float(inner_rmse),
        "Weight_Mean": float(weights.mean()),
        "Weight_Min": float(weights.min()),
        "Weight_Max": float(weights.max()),
        **m,
        "Seconds": float(elapsed),
    }

    param_row = {
        "Training": "MaterialBalancedWeight",
        "Model": model_name,
        "Target": target,
        "Outer_Fold": int(outer_fold),
        "Inner_Best_RMSE": float(inner_rmse),
        "Search_Seed": int(search_seed),
        "Search_N_Iter": int(n_iter),
        "Best_Params_JSON": json.dumps(
            best_params,
            ensure_ascii=False,
            sort_keys=True,
        ),
    }

    pred_df = master.loc[
        val_mask,
        [MATERIAL_COL, FAMILY_COL],
    ].copy()

    pred_df.insert(
        0,
        "Master_Index",
        master.index[val_mask].to_numpy(),
    )

    pred_df["Training"] = "MaterialBalancedWeight"
    pred_df["Outer_Fold"] = int(outer_fold)
    pred_df["Model"] = model_name
    pred_df["Target"] = target
    pred_df["y_true"] = y.loc[val_mask].to_numpy(dtype=float)
    pred_df["y_pred"] = pred
    pred_df["residual"] = pred_df["y_true"] - pred_df["y_pred"]

    save_json(paths["metric"], metric_row)
    save_json(paths["params"], param_row)
    pred_df.to_csv(paths["pred"], index=False)
    weight_audit.to_csv(paths["weights"], index=False)
    joblib.dump(best_model, paths["model"], compress=3)

    print(
        f"[{target:>3}] {model_name:<12} fold={outer_fold} "
        f"R2={m['R2']:.4f} "
        f"MAE={m['MAE']:.4f} "
        f"RMSE={m['RMSE']:.4f} "
        f"innerRMSE={inner_rmse:.4f} "
        f"w=[{weights.min():.3f},{weights.max():.3f}]"
    )

    return metric_row, param_row, pred_df, weight_audit


# ============================================================
# 9. RUN ALL TARGETS / MODELS / OUTER FOLDS
# ============================================================

def run_weighted_nested_cv(master, X, folds, models, spaces):
    fold_rows = []
    param_rows = []
    pred_rows = []
    audit_rows = []

    fold_values = sorted(pd.unique(folds))

    for target in TARGETS:
        print(
            f"\n--- Target={target} | "
            f"RandomizedSearch n_iter={SEARCH_N_ITER_BY_TARGET[target]} ---"
        )

        for model_name in MODEL_ORDER:
            for outer_fold in fold_values:
                mr, pr, pd_, wa = run_outer_task(
                    master=master,
                    X=X,
                    folds=folds,
                    target=target,
                    model_name=model_name,
                    estimator=models[model_name],
                    search_space=spaces[model_name],
                    outer_fold=int(outer_fold),
                )

                fold_rows.append(mr)
                param_rows.append(pr)
                pred_rows.append(pd_)
                audit_rows.append(wa)

                pd.DataFrame(fold_rows).to_csv(
                    OUTPUT_DIR / "Run24_running_fold_metrics.csv",
                    index=False,
                )

    fold_metrics = pd.DataFrame(fold_rows)
    best_params = pd.DataFrame(param_rows)
    predictions = pd.concat(pred_rows, ignore_index=True)
    weight_audit = pd.concat(audit_rows, ignore_index=True)

    summary_rows = []

    for (model_name, target), g in fold_metrics.groupby(
        ["Model", "Target"],
        sort=False,
    ):
        oof = predictions[
            (predictions["Model"] == model_name)
            & (predictions["Target"] == target)
        ]

        pooled = calc_metrics(
            oof["y_true"].to_numpy(),
            oof["y_pred"].to_numpy(),
        )

        summary_rows.append({
            "Training": "MaterialBalancedWeight",
            "Model": model_name,
            "Target": target,
            "N_Folds": int(g["Outer_Fold"].nunique()),
            "R2_mean": float(g["R2"].mean()),
            "R2_std": float(g["R2"].std(ddof=1)),
            "MAE_mean": float(g["MAE"].mean()),
            "MAE_std": float(g["MAE"].std(ddof=1)),
            "RMSE_mean": float(g["RMSE"].mean()),
            "RMSE_std": float(g["RMSE"].std(ddof=1)),
            "R2_OOF": pooled["R2"],
            "MAE_OOF": pooled["MAE"],
            "RMSE_OOF": pooled["RMSE"],
            "OOF_n": int(len(oof)),
        })

    summary = pd.DataFrame(summary_rows)

    target_order = {t: i for i, t in enumerate(TARGETS)}
    model_order = {m: i for i, m in enumerate(MODEL_ORDER)}

    summary["_T"] = summary["Target"].map(target_order)
    summary["_M"] = summary["Model"].map(model_order)

    summary = (
        summary
        .sort_values(["_T", "_M"])
        .drop(columns=["_T", "_M"])
        .reset_index(drop=True)
    )

    return fold_metrics, summary, predictions, best_params, weight_audit


# ============================================================
# 10. WINNERS
# ============================================================

def select_winners(summary, fold_metrics):
    rows = []

    for target in TARGETS:
        sub = summary[summary["Target"] == target].copy()

        sub = sub.sort_values(
            ["R2_OOF", "RMSE_OOF", "MAE_OOF"],
            ascending=[False, True, True],
        )

        w = sub.iloc[0]

        g = fold_metrics[
            (fold_metrics["Target"] == target)
            & (fold_metrics["Model"] == w["Model"])
        ]

        best = (
            g.sort_values(
                ["R2", "RMSE", "MAE"],
                ascending=[False, True, True],
            )
            .iloc[0]
        )

        worst = (
            g.sort_values(
                ["R2", "RMSE", "MAE"],
                ascending=[True, False, False],
            )
            .iloc[0]
        )

        rows.append({
            "Target": target,
            "Winner": str(w["Model"]),
            "R2_OOF": float(w["R2_OOF"]),
            "RMSE_OOF": float(w["RMSE_OOF"]),
            "MAE_OOF": float(w["MAE_OOF"]),
            "R2_mean": float(w["R2_mean"]),
            "R2_std": float(w["R2_std"]),
            "Best_Fold": int(best["Outer_Fold"]),
            "Best_Fold_R2": float(best["R2"]),
            "Worst_Fold": int(worst["Outer_Fold"]),
            "Worst_Fold_R2": float(worst["R2"]),
        })

    return pd.DataFrame(rows)


# ============================================================
# 11. FINAL WINNER MODEL ARCHIVE
# ============================================================

def final_winner_model_path(target, model_name, fold):
    return FINAL_MODEL_DIR / f"{target}__{model_name}__fold{fold}.joblib"


def archive_final_winner_models(winners, best_params):
    rows = []

    for target in TARGETS:
        win = winners[winners["Target"] == target]
        if len(win) != 1:
            raise RuntimeError(f"Expected one winner for {target}.")

        model_name = str(win.iloc[0]["Winner"])

        for fold in range(1, OUTER_FOLDS + 1):
            src = checkpoint_paths(target, model_name, fold)["model"]
            if not src.exists():
                raise FileNotFoundError(f"Missing stored winner model: {src}")

            dst = final_winner_model_path(target, model_name, fold)
            shutil.copy2(src, dst)

            p = best_params[
                (best_params["Target"] == target)
                & (best_params["Model"] == model_name)
                & (best_params["Outer_Fold"] == fold)
            ]

            if len(p) != 1:
                raise RuntimeError(
                    f"Expected one best-param row for "
                    f"{target}/{model_name}/fold{fold}."
                )

            rows.append({
                "Target": target,
                "Winner": model_name,
                "Outer_Fold": fold,
                "Model_Path": str(dst),
                "Best_Params_JSON": str(
                    p.iloc[0]["Best_Params_JSON"]
                ),
            })

    manifest = pd.DataFrame(rows)
    manifest.to_csv(
        OUTPUT_DIR / "Run24_Final_Winner_Model_Manifest.csv",
        index=False,
    )
    return manifest


# ============================================================
# 12. STRICT SHAP + PERMUTATION
# ============================================================

def extract_tree_shap_values(model, X_eval):
    import shap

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

    values = np.asarray(values, dtype=float)

    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[:, :, 0]

    if values.shape != X_eval.shape:
        raise RuntimeError(
            f"SHAP shape mismatch: {values.shape} vs X={X_eval.shape}"
        )

    return values


def save_shap_plots(target, X_plot, shap_values):
    import shap

    plt.figure()
    shap.summary_plot(
        shap_values,
        X_plot,
        show=False,
        max_display=20,
    )
    plt.tight_layout()
    plt.savefig(
        SHAP_DIR / f"{target}_SHAP_Beeswarm.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    plt.figure()
    shap.summary_plot(
        shap_values,
        X_plot,
        plot_type="bar",
        show=False,
        max_display=20,
    )
    plt.tight_layout()
    plt.savefig(
        SHAP_DIR / f"{target}_SHAP_Bar.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def save_permutation_plot(target, summary_df):
    top = (
        summary_df
        .sort_values("Permutation_Mean_R2_Drop", ascending=False)
        .head(20)
        .sort_values("Permutation_Mean_R2_Drop", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(
        top["Feature"],
        top["Permutation_Mean_R2_Drop"],
        xerr=top["Permutation_Std_Across_Folds"],
    )
    ax.set_xlabel("Mean decrease in held-out R² after permutation")
    ax.set_ylabel("Feature")
    ax.set_title(f"{target}: strict held-out permutation importance")
    fig.tight_layout()
    fig.savefig(
        PERM_DIR / f"{target}_Permutation_Top20.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def run_strict_interpretation(master, X, folds, winners, predictions):
    all_shap_global = []
    all_perm_summary = []
    verification_rows = []

    for target in TARGETS:
        win = winners[winners["Target"] == target]
        model_name = str(win.iloc[0]["Winner"])

        print("\n" + "=" * 96)
        print(f"STRICT INTERPRETATION | Target={target} | Winner={model_name}")
        print("=" * 96)

        target_shap_frames = []
        target_x_frames = []
        target_perm_frames = []

        for fold in range(1, OUTER_FOLDS + 1):
            test_mask = (folds == fold).to_numpy()
            X_test = X.loc[test_mask]
            y_test = (
                master.loc[test_mask, target]
                .astype(float)
                .to_numpy()
            )

            model_path = final_winner_model_path(
                target,
                model_name,
                fold,
            )
            model = joblib.load(model_path)

            loaded_pred = np.asarray(
                model.predict(X_test),
                dtype=float,
            )

            saved = predictions[
                (predictions["Target"] == target)
                & (predictions["Model"] == model_name)
                & (predictions["Outer_Fold"] == fold)
            ].copy()

            saved = (
                saved.sort_values("Master_Index")
                .reset_index(drop=True)
            )

            test_indices = master.index[test_mask].to_numpy()

            if not np.array_equal(
                saved["Master_Index"].to_numpy(),
                test_indices,
            ):
                raise RuntimeError(
                    f"Prediction index mismatch for "
                    f"{target}/{model_name}/fold{fold}."
                )

            max_abs_diff = float(
                np.max(
                    np.abs(
                        loaded_pred
                        - saved["y_pred"].to_numpy(dtype=float)
                    )
                )
            )

            verification_rows.append({
                "Target": target,
                "Winner": model_name,
                "Outer_Fold": fold,
                "Max_Abs_Prediction_Diff_After_Load": max_abs_diff,
                "Verified": bool(max_abs_diff <= MODEL_RELOAD_ATOL),
            })

            if max_abs_diff > MODEL_RELOAD_ATOL:
                raise RuntimeError(
                    f"Serialized model mismatch: "
                    f"{target}/{model_name}/fold{fold}, "
                    f"max diff={max_abs_diff}"
                )

            if (
                SHAP_MAX_ROWS_PER_FOLD is None
                or len(X_test) <= SHAP_MAX_ROWS_PER_FOLD
            ):
                shap_idx = X_test.index.to_numpy()
            else:
                rng = np.random.default_rng(
                    RANDOM_STATE
                    + 100 * TARGETS.index(target)
                    + fold
                )
                shap_idx = np.sort(
                    rng.choice(
                        X_test.index.to_numpy(),
                        size=SHAP_MAX_ROWS_PER_FOLD,
                        replace=False,
                    )
                )

            X_shap = X.loc[shap_idx].copy()
            shap_values = extract_tree_shap_values(model, X_shap)

            shap_df = pd.DataFrame(
                shap_values,
                columns=X.columns,
                index=shap_idx,
            )
            shap_df.insert(0, "Master_Index", shap_idx)
            shap_df.insert(1, "Outer_Fold", fold)
            target_shap_frames.append(shap_df)

            x_df = X_shap.copy()
            x_df.insert(0, "Master_Index", shap_idx)
            x_df.insert(1, "Outer_Fold", fold)
            target_x_frames.append(x_df)

            perm = permutation_importance(
                model,
                X_test,
                y_test,
                scoring="r2",
                n_repeats=PERM_REPEATS,
                random_state=(
                    RANDOM_STATE
                    + 1000 * TARGETS.index(target)
                    + fold
                ),
                n_jobs=1,
            )

            target_perm_frames.append(
                pd.DataFrame({
                    "Target": target,
                    "Winner": model_name,
                    "Outer_Fold": fold,
                    "Feature": X.columns,
                    "Permutation_Mean_R2_Drop": perm.importances_mean,
                    "Permutation_Std_Repeats": perm.importances_std,
                })
            )

            print(
                f"[{target}] fold={fold} "
                f"SHAP rows={len(X_shap)} | "
                f"perm repeats={PERM_REPEATS} | "
                f"reload diff={max_abs_diff:.3e}"
            )

        shap_all = pd.concat(target_shap_frames, ignore_index=True)
        x_all = pd.concat(target_x_frames, ignore_index=True)

        feature_cols = list(X.columns)

        mean_abs = (
            shap_all[feature_cols]
            .abs()
            .mean(axis=0)
            .sort_values(ascending=False)
        )

        mean_signed = shap_all[feature_cols].mean(axis=0)

        shap_global = pd.DataFrame({
            "Target": target,
            "Winner": model_name,
            "Feature": mean_abs.index,
            "Mean_Abs_SHAP": mean_abs.values,
            "Mean_SHAP": [
                float(mean_signed[f])
                for f in mean_abs.index
            ],
        })
        shap_global["Rank"] = np.arange(1, len(shap_global) + 1)

        shap_global.to_csv(
            SHAP_DIR / f"{target}_SHAP_Global_Importance.csv",
            index=False,
        )

        if SAVE_ROW_LEVEL_SHAP:
            shap_all.to_csv(
                SHAP_DIR / f"{target}_SHAP_OOF_Values.csv",
                index=False,
            )

        save_shap_plots(
            target,
            x_all[feature_cols],
            shap_all[feature_cols].to_numpy(dtype=float),
        )

        all_shap_global.append(shap_global)

        perm_by_fold = pd.concat(
            target_perm_frames,
            ignore_index=True,
        )

        perm_by_fold.to_csv(
            PERM_DIR / f"{target}_Permutation_ByFold.csv",
            index=False,
        )

        perm_summary = (
            perm_by_fold
            .groupby("Feature", as_index=False)
            .agg(
                Permutation_Mean_R2_Drop=(
                    "Permutation_Mean_R2_Drop",
                    "mean",
                ),
                Permutation_Std_Across_Folds=(
                    "Permutation_Mean_R2_Drop",
                    "std",
                ),
                Min_Fold_R2_Drop=(
                    "Permutation_Mean_R2_Drop",
                    "min",
                ),
                Max_Fold_R2_Drop=(
                    "Permutation_Mean_R2_Drop",
                    "max",
                ),
            )
            .sort_values(
                "Permutation_Mean_R2_Drop",
                ascending=False,
            )
            .reset_index(drop=True)
        )

        perm_summary.insert(0, "Winner", model_name)
        perm_summary.insert(0, "Target", target)
        perm_summary["Rank"] = np.arange(1, len(perm_summary) + 1)

        perm_summary.to_csv(
            PERM_DIR / f"{target}_Permutation_Summary.csv",
            index=False,
        )

        save_permutation_plot(target, perm_summary)
        all_perm_summary.append(perm_summary)

    verification = pd.DataFrame(verification_rows)
    verification.to_csv(
        INTERPRETATION_DIR / "Winner_Model_Reload_Verification.csv",
        index=False,
    )

    pd.concat(
        all_shap_global,
        ignore_index=True,
    ).to_csv(
        SHAP_DIR / "AllTargets_SHAP_Global_Importance.csv",
        index=False,
    )

    pd.concat(
        all_perm_summary,
        ignore_index=True,
    ).to_csv(
        PERM_DIR / "AllTargets_Permutation_Summary.csv",
        index=False,
    )

    return verification


# ============================================================
# 13. MAIN
# ============================================================

def main():
    make_dirs()
    preflight()

    master = pd.read_csv(MASTER_PATH).reset_index(drop=True)
    validate_master(master)

    master[MATERIAL_COL] = master[MATERIAL_COL].astype(str)
    master[FAMILY_COL] = master[FAMILY_COL].astype(str).str.strip()

    X = build_features(master)

    # Internal deterministic Original fold map.
    material_table = build_material_table(master)
    fold_map = make_original_fold_map(material_table)
    fold_map.to_csv(
        OUTPUT_DIR / "Run24_Outer_Fold_Map.csv",
        index=False,
    )

    folds = expand_fold_map(master, fold_map)
    fold_report = save_fold_report(master, folds)

    print("=" * 104)
    print("Run24 - PAPER FINAL STRICT UNSEEN-MATERIAL MODEL")
    print("=" * 104)
    print(f"Started at: {now_text()}")
    print(f"Master: {MASTER_PATH.resolve()}")
    print(f"Master rows: {len(master)}")
    print(
        f"Unique absorber materials: "
        f"{master[MATERIAL_COL].nunique()}"
    )
    print(
        f"Features: {X.shape[1]} "
        "(Raw24 + 3 Abs_Family one-hot)"
    )
    print("Derived input features: 0")
    print(f"Targets: {TARGETS}")
    print(f"Models: {MODEL_ORDER}")
    print(
        "Outer folds: internally generated target-free Original fold map "
        "(same logic as Run03B Original)"
    )
    print(f"Inner GroupKFold: {INNER_FOLDS}")
    print(f"Search iterations: {SEARCH_N_ITER_BY_TARGET}")
    print(
        "Training: equal TOTAL fit weight per outer-train absorber material"
    )
    print("Weights use targets: FALSE")
    print("Inner validation score weighted: FALSE")
    print("Final metrics weighted: FALSE")
    print(f"Resume: {RESUME}")

    print("\nOuter fold distribution:")
    print(fold_report.to_string(index=False))

    models, spaces = build_models()

    (
        fold_metrics,
        summary,
        predictions,
        best_params,
        weight_audit,
    ) = run_weighted_nested_cv(
        master,
        X,
        folds,
        models,
        spaces,
    )

    winners = select_winners(summary, fold_metrics)

    fold_metrics.to_csv(
        OUTPUT_DIR / "Run24_Weighted_Fold_Metrics.csv",
        index=False,
    )
    summary.to_csv(
        OUTPUT_DIR / "Run24_Weighted_Summary.csv",
        index=False,
    )
    predictions.to_csv(
        OUTPUT_DIR / "Run24_Weighted_OOF_Predictions.csv",
        index=False,
    )
    best_params.to_csv(
        OUTPUT_DIR / "Run24_Weighted_Best_Params.csv",
        index=False,
    )
    weight_audit.to_csv(
        OUTPUT_DIR / "Run24_Weight_Audit.csv",
        index=False,
    )
    winners.to_csv(
        OUTPUT_DIR / "Run24_Winners.csv",
        index=False,
    )

    # Paper-ready compact table.
    winners[
        [
            "Target",
            "Winner",
            "R2_OOF",
            "RMSE_OOF",
            "MAE_OOF",
            "R2_mean",
            "R2_std",
            "Best_Fold",
            "Best_Fold_R2",
            "Worst_Fold",
            "Worst_Fold_R2",
        ]
    ].to_csv(
        OUTPUT_DIR / "Run24_Paper_Final_Summary.csv",
        index=False,
    )

    manifest = archive_final_winner_models(
        winners,
        best_params,
    )

    verification = run_strict_interpretation(
        master=master,
        X=X,
        folds=folds,
        winners=winners,
        predictions=predictions,
    )

    save_json(
        OUTPUT_DIR / "Run24_Metadata.json",
        {
            "script": "Run24_Strict_UnseenMaterial_Paper_Final.py",
            "generated_at": now_text(),
            "master": str(MASTER_PATH),
            "master_sha256": file_sha256(MASTER_PATH),
            "master_rows": int(len(master)),
            "unique_absorber_materials": int(
                master[MATERIAL_COL].nunique()
            ),
            "targets": TARGETS,
            "models": MODEL_ORDER,
            "features": "Raw24 + Abs_Family one-hot",
            "feature_count": int(X.shape[1]),
            "derived_input_feature_count": 0,
            "material_id_used_as_feature": False,
            "outer_fold_generation": (
                "Internal deterministic target-free Original fold construction: "
                "Sample_Count + SHA256 tie-break; no target values used"
            ),
            "outer_folds": OUTER_FOLDS,
            "inner_group_folds": INNER_FOLDS,
            "weight_formula": (
                "N_outer_train / "
                "(N_outer_train_materials * n_rows_of_material)"
            ),
            "weights_use_targets": False,
            "inner_validation_score_weighted": False,
            "final_metrics_weighted": False,
            "search_n_iter": SEARCH_N_ITER_BY_TARGET,
            "n_jobs_search": N_JOBS_SEARCH,
            "model_threads": MODEL_THREADS,
            "random_state": RANDOM_STATE,
            "resume": RESUME,
            "final_winner_model_manifest": (
                "Run24_Final_Winner_Model_Manifest.csv"
            ),
            "shap_scope": (
                "final winner only; each fold explained only on that fold's "
                "untouched outer-test absorber materials"
            ),
            "permutation_scope": (
                "final winner only; each fold evaluated only on that fold's "
                "untouched outer-test absorber materials"
            ),
            "permutation_scoring": "R2",
            "permutation_repeats": PERM_REPEATS,
            "model_reload_atol": MODEL_RELOAD_ATOL,
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": package_version("scikit-learn"),
            "xgboost": package_version("xgboost"),
            "lightgbm": package_version("lightgbm"),
            "catboost": package_version("catboost"),
            "shap": package_version("shap"),
        },
    )

    print("\n" + "=" * 104)
    print("RUN24 PAPER FINAL WINNER SUMMARY")
    print("=" * 104)

    print(
        winners.to_string(
            index=False,
            formatters={
                "R2_OOF": lambda x: f"{x:.6f}",
                "RMSE_OOF": lambda x: f"{x:.6f}",
                "MAE_OOF": lambda x: f"{x:.6f}",
                "R2_mean": lambda x: f"{x:.6f}",
                "R2_std": lambda x: f"{x:.6f}",
                "Best_Fold_R2": lambda x: f"{x:.6f}",
                "Worst_Fold_R2": lambda x: f"{x:.6f}",
            },
        )
    )

    print("\nFinal winner models:")
    print(
        manifest[
            ["Target", "Winner", "Outer_Fold", "Model_Path"]
        ].to_string(index=False)
    )

    print("\nReload verification:")
    print(verification.to_string(index=False))

    print("\n" + "=" * 104)
    print(
        "Run24 finished successfully: "
        "strict unseen-material training + winner archive + SHAP + permutation."
    )
    print("=" * 104)
    print(f"Outputs: {OUTPUT_DIR.resolve()}")
    print(f"Finished at: {now_text()}")


if __name__ == "__main__":
    main()
