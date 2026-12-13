#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run28: ETL/HTL material-pair grouped nested CV, derived from Run24.
Run with --audit-only for split validation; --smoke for 1 small search;
no flags for full 4-target x 4-model x 5-fold training. Separate outputs.
Weights deliberately follow original Run24: computed on outer-train and
sliced during inner CV; no outer-test rows or targets enter the weights.
"""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
import argparse, hashlib, json, platform, sys, time
from importlib import metadata
from pathlib import Path
from typing import Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
N_JOBS_SEARCH = 6
ETL = "ETL_Material_ID"
HTL = "HTL_Material_ID"
GROUP = "ETL_HTL_Pair"
FIXED_WINNERS = {"Voc":"CatBoost", "Jsc":"CatBoost", "FF":"RandomForest", "PCE":"LightGBM"}


RANDOM_STATE = 42

OUTER_FOLDS = 5

INNER_FOLDS = 3

MODEL_THREADS = 1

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


def atomic_csv(df, path):
    tmp = path.with_name(path.name + '.tmp')
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def atomic_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    save_json(tmp, obj)
    tmp.replace(path)


def pair_keys(master):
    return pd.Series([json.dumps([e,h], ensure_ascii=False, separators=(',', ':'))
                      for e,h in zip(master[ETL], master[HTL])], index=master.index)


def build_pair_folds(groups):
    counts = groups.value_counts()
    loads = [0]*OUTER_FOLDS
    ns = [0]*OUTER_FOLDS
    assignments = {}
    keys = sorted(counts.index, key=lambda k: (-int(counts[k]), hashlib.sha256(
        f'{RANDOM_STATE}|etl_htl|{k}'.encode('utf8')).hexdigest()))
    for k in keys:
        f = min(range(OUTER_FOLDS), key=lambda j: (loads[j], ns[j], j))
        assignments[k] = f+1
        loads[f] += int(counts[k]); ns[f] += 1
    return groups.map(assignments).astype(int)


def make_split_audit(master, groups, folds, out):
    rowmap = master[[MATERIAL_COL, FAMILY_COL, ETL, HTL]].copy()
    rowmap.insert(0, 'Master_Index', master.index)
    rowmap[GROUP] = groups
    rowmap['Outer_Fold'] = folds
    for col in ['Abs_Seen','ETL_Seen','HTL_Seen']:
        rowmap[col] = False
    reports, inner_reports = [], []
    for fold in range(1, OUTER_FOLDS+1):
        train = folds != fold; test = ~train
        assert not set(groups[train]) & set(groups[test])
        tr = master.loc[train]; te = master.loc[test]
        for col, flag in [(MATERIAL_COL,'Abs_Seen'),(ETL,'ETL_Seen'),(HTL,'HTL_Seen')]:
            rowmap.loc[test, flag] = te[col].isin(tr[col]).values
        a = rowmap.loc[test,'Abs_Seen']; e = rowmap.loc[test,'ETL_Seen']; h = rowmap.loc[test,'HTL_Seen']
        reports.append({'Outer_Fold':fold,'Train_n':len(tr),'Test_n':len(te),
            'Train_Pairs':groups[train].nunique(),'Test_Pairs':groups[test].nunique(),
            'Test_Absorbers':te[MATERIAL_COL].nunique(),
            'Seen_Test_Absorbers':te.loc[a,MATERIAL_COL].nunique(),
            'Seen_Abs_Rows':int(a.sum()),'Unseen_Abs_Rows':int((~a).sum()),
            'Seen_ETL_HTL_Rows':int((e&h).sum()),'All_3_Seen_Rows':int((a&e&h).sum())})
        train_groups = groups[train].to_numpy()
        for j,(i,v) in enumerate(GroupKFold(n_splits=INNER_FOLDS).split(tr, groups=train_groups),1):
            assert not set(train_groups[i]) & set(train_groups[v])
            inner_reports.append({'Outer_Fold':fold,'Inner_Fold':j,'Train_n':len(i),'Validation_n':len(v),
              'Train_Pairs':len(set(train_groups[i])),'Validation_Pairs':len(set(train_groups[v])), 'Pair_Overlap':0})
    rowmap['All_3_Seen'] = rowmap[['Abs_Seen','ETL_Seen','HTL_Seen']].all(axis=1)
    rowmap['Coverage'] = np.select([rowmap.All_3_Seen,rowmap.Abs_Seen],['All3Seen','AbsSeen_TransportUnseen'],default='AbsUnseen')
    pm = rowmap.groupby([GROUP,ETL,HTL,'Outer_Fold'],as_index=False).size().rename(columns={'size':'Sample_Count'})
    assert len(pm)==groups.nunique() and len(rowmap)==len(master)
    atomic_csv(rowmap,out/'Run28_Row_Fold_Map.csv'); atomic_csv(pm,out/'Run28_Pair_Fold_Map.csv')
    report=pd.DataFrame(reports); atomic_csv(report,out/'Run28_Outer_Fold_Report.csv')
    atomic_csv(pd.DataFrame(inner_reports),out/'Run28_Inner_Fold_Audit.csv')
    print(report.to_string(index=False),flush=True)
    print('Coverage:',rowmap.Coverage.value_counts().to_dict(),flush=True)
    return rowmap


def run_task(master,X,folds,rowmap,models,spaces,target,model,fold,out):
    folder=out/'checkpoints'/target/model/str(fold); folder.mkdir(parents=True,exist_ok=True)
    done=folder/'done.json'; pp=folder/'predictions.csv'; wp=folder/'weights.csv'; mp=folder/'model.joblib'
    te=folds.eq(fold); tr=~te
    if done.exists():
        r=json.loads(done.read_text(encoding='utf8')); p=pd.read_csv(pp)
        if not mp.exists() or not wp.exists() or not np.array_equal(p.Master_Index.values,master.index[te].values) or not np.isfinite(p.y_pred).all():
            raise RuntimeError('Invalid checkpoint: '+str(folder))
        print('[RESUME]',target,model,fold,flush=True); return r,p
    print('[START]',target,model,fold,flush=True); t0=time.perf_counter()
    w,wa=make_material_balanced_weights(master.loc[tr,MATERIAL_COL]); y=master[target].astype(float)
    est,params,inner_rmse,n_inner,n_iter,seed=tune_weighted_model(model,target,fold,models[model],spaces[model],X.loc[tr],y.loc[tr],rowmap.loc[tr,GROUP].to_numpy(),w)
    pred=np.asarray(est.predict(X.loc[te]),dtype=float)
    if not np.isfinite(pred).all(): raise RuntimeError('Nonfinite predictions')
    p=rowmap.loc[te].copy(); p['Training']='MaterialBalancedWeight'; p['Target']=target;p['Model']=model;p['y_true']=y.loc[te].values;p['y_pred']=pred;p['residual']=p.y_true-p.y_pred
    r={'Target':target,'Model':model,'Training':'MaterialBalancedWeight','Outer_Fold':fold,'Train_n':int(tr.sum()),'Validation_n':int(te.sum()),'Inner_Best_RMSE':inner_rmse,'Search_Seed':seed,'Search_N_Iter':n_iter,'Inner_Folds':n_inner,'Best_Params_JSON':json.dumps(json_safe(params),sort_keys=True),**calc_metrics(p.y_true,p.y_pred),'Seconds':time.perf_counter()-t0,'Model_Path':str(mp.relative_to(out))}
    tmp=mp.with_name('model.tmp'); joblib.dump(est,tmp,compress=3);tmp.replace(mp)
    atomic_csv(p,pp);atomic_csv(wa,wp);atomic_json(done,r)
    print('[DONE]',target,model,fold,'R2=',r['R2'],'inner RMSE=',inner_rmse,flush=True)
    return r,p


def subgroup_summary(p, label):
    rows=[]
    for (target,model),g in p.groupby(['Target','Model'],sort=False):
        for scope,sub in [('All',g),('AbsSeen',g[g.Abs_Seen]),('All3Seen',g[g.All_3_Seen]),('AbsUnseen',g[~g.Abs_Seen]),('AbsSeen_TransportUnseen',g[g.Abs_Seen & ~g.All_3_Seen])]:
            if len(sub)<2 or sub.y_true.nunique()<2: continue
            rows.append({'Selection':label,'Target':target,'Model':model,'Scope':scope,'Rows':len(sub),'Absorbers':sub[MATERIAL_COL].nunique(),**calc_metrics(sub.y_true,sub.y_pred)})
    return pd.DataFrame(rows)


def main():
    global N_JOBS_SEARCH
    ap=argparse.ArgumentParser(); ap.add_argument('--master',type=Path,default=Path(__file__).resolve().parent/'SCAPS_ML_Master_Dataset_v1.csv');ap.add_argument('--jobs',type=int,default=6)
    mode=ap.add_mutually_exclusive_group();mode.add_argument('--audit-only',action='store_true');mode.add_argument('--smoke',action='store_true'); args=ap.parse_args()
    if args.jobs<1: ap.error('--jobs must be positive')
    N_JOBS_SEARCH=args.jobs
    out=Path(__file__).resolve().parent/('Run28_ETL_HTL_Grouped_'+('audit' if args.audit_only else 'smoke' if args.smoke else 'outputs'));out.mkdir(parents=True,exist_ok=True)
    with args.master.open('rb') as f: master=pd.read_csv(f).reset_index(drop=True)
    validate_master(master)
    if len(master)!=10011 or master[MATERIAL_COL].nunique()!=75: raise ValueError('Expected corrected 10011-row, 75-absorber Master')
    for col in [MATERIAL_COL,FAMILY_COL,ETL,HTL]:
        if master[col].isna().any(): raise ValueError('Missing ID: '+col)
        master[col]=master[col].astype(str).str.strip()
        if master[col].eq('').any(): raise ValueError('Empty ID: '+col)
    groups=pair_keys(master); folds=build_pair_folds(groups); X=build_features(master)
    if groups.nunique()!=74: raise ValueError('Expected 74 material pairs')
    if args.smoke:
        SEARCH_N_ITER_BY_TARGET['PCE']=1
    versions={k:package_version(k) for k in ['numpy','pandas','scikit-learn','joblib','catboost','xgboost','lightgbm']}
    config={'master_sha256':file_sha256(args.master),'script_sha256':file_sha256(Path(__file__)),'python':sys.version,'platform':platform.platform(),'versions':versions,'features':list(X.columns),'search_iterations':SEARCH_N_ITER_BY_TARGET,'weight_policy':'Run24 outer-train weights sliced during inner CV','outer_split':'pair counts descending, SHA256 tie-break, least row load then group count then fold index','inner_split':'GroupKFold(3) by ETL/HTL material pair','seed':RANDOM_STATE,'mode':'audit' if args.audit_only else 'smoke' if args.smoke else 'full'}
    cfg=out/'Run28_Metadata.json'
    if cfg.exists() and json.loads(cfg.read_text(encoding='utf8'))!=config: raise RuntimeError('Existing output has a different fingerprint/config/environment; rename output directory before rerunning')
    atomic_json(cfg,config)
    rowmap=make_split_audit(master,groups,folds,out)
    if args.audit_only: return
    models,spaces=build_models(); records=[]; preds=[]
    tasks=[('PCE','LightGBM',1)] if args.smoke else [(t,m,f) for t in TARGETS for m in MODEL_ORDER for f in range(1,6)]
    for i,(t,m,f) in enumerate(tasks,1):
        print('Task %d/%d'%(i,len(tasks)),flush=True)
        r,p=run_task(master,X,folds,rowmap,models,spaces,t,m,f,out);records.append(r);preds.append(p)
        atomic_csv(pd.DataFrame(records),out/'Run28_running_fold_metrics.csv')
    fm=pd.DataFrame(records); oof=pd.concat(preds,ignore_index=True)
    atomic_csv(fm,out/'Run28_Weighted_Fold_Metrics.csv'); atomic_csv(oof,out/'Run28_Weighted_OOF_Predictions.csv')
    if args.smoke: print('SMOKE ONLY; not publication results'); return
    summary=[]
    for (t,m),g in oof.groupby(['Target','Model'],sort=False):
        if len(g)!=len(master) or g.Master_Index.nunique()!=len(master): raise RuntimeError('Incomplete OOF')
        s=fm[(fm.Target==t)&(fm.Model==m)]; mm=calc_metrics(g.y_true,g.y_pred)
        summary.append({'Target':t,'Model':m,'R2_OOF':mm['R2'],'RMSE_OOF':mm['RMSE'],'MAE_OOF':mm['MAE'],'R2_mean':s.R2.mean(),'R2_std':s.R2.std(ddof=1),'OOF_n':len(g)})
    summary=pd.DataFrame(summary); atomic_csv(summary,out/'Run28_Weighted_Summary.csv')
    winners=summary.sort_values(['R2_OOF','RMSE_OOF','MAE_OOF'],ascending=[False,True,True]).groupby('Target',sort=False).head(1)
    atomic_csv(winners,out/'Run28_Winners_Descriptive.csv')
    fixed=oof[oof.Model.eq(oof.Target.map(FIXED_WINNERS))].copy()
    fs=summary[summary.Model.eq(summary.Target.map(FIXED_WINNERS))];atomic_csv(fs,out/'Run28_Fixed_R24_Models_Summary.csv')
    # Select algorithm using inner validation only, independently for each outer fold.
    chosen=fm.sort_values(['Inner_Best_RMSE','Model']).groupby(['Target','Outer_Fold'],sort=False).head(1)
    nested=oof.merge(chosen[['Target','Outer_Fold','Model']],on=['Target','Outer_Fold','Model'],how='inner'); atomic_csv(chosen,out/'Run28_Inner_Selected_Models.csv')
    atomic_csv(nested,out/'Run28_Inner_Selected_OOF.csv')
    nested_rows=[]
    for t,g in nested.groupby('Target'):
        assert len(g)==len(master) and g.Master_Index.nunique()==len(master)
        s=chosen[chosen.Target==t]; mm=calc_metrics(g.y_true,g.y_pred)
        nested_rows.append({'Target':t,'R2_OOF':mm['R2'],'RMSE_OOF':mm['RMSE'],'MAE_OOF':mm['MAE'],'R2_mean':s.R2.mean(),'R2_std':s.R2.std(ddof=1),'OOF_n':len(g)})
    atomic_csv(pd.DataFrame(nested_rows),out/'Run28_Inner_Selected_Summary.csv')
    nested2=nested.copy();nested2['Model']='InnerSelected'
    atomic_csv(pd.concat([subgroup_summary(oof,'FixedAlgorithm'),subgroup_summary(nested2,'InnerSelected')],ignore_index=True),out/'Run28_Coverage_Subgroup_Metrics.csv')
    atomic_csv(fm[['Target','Model','Outer_Fold','Model_Path','Best_Params_JSON']],out/'Run28_Model_Manifest.csv')
    print('\nALL MODELS\n',summary.to_string(index=False), '\nINNER SELECTED\n',pd.DataFrame(nested_rows).to_string(index=False),flush=True)
    print('RUN28 COMPLETE:',out,flush=True)

if __name__=='__main__':
    main()
