#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run44: matched-label comparison; no candidate selection or full-data refit.
Python 3.10 / sklearn 1.7 / pandas 2.3; run on server, not old Windows environment.
"""
import argparse, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, joblib, catboost, lightgbm
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr

SEED = 42
RAW24 = [f'{layer}_{name}' for layer in ['Abs','ETL','HTL'] for name in ['Thickness_nm','Eg_eV','Chi_eV','Eps_r','mu_n','mu_p','log10_'+('ND' if layer=='ETL' else 'NA'),'log10_Nt']]
FAMILIES = ['A3BX','A3BX3','ABX3']
FEATURES = RAW24 + ['Abs_Family_'+f for f in FAMILIES]
TARGETS = ['Voc','Jsc','FF','PCE']
FILES = {'Original':'Original_Matched_1405.csv','P0':'P0_Matched_1405.csv','P1':'P1_Matched_1405.csv'}
ID = 'Master_Row_ID'
META = [ID,'Abs_Family','Abs_Material_ID','Abs_ParamSet_ID','ETL_Material_ID','ETL_ParamSet_ID','HTL_Material_ID','HTL_ParamSet_ID']
# Small, predeclared grid: algorithms inherited from R24, NOT selected on Run33 OOF.
GRID = {
 'Voc':[dict(iterations=400,depth=4,learning_rate=.05,l2_leaf_reg=5),dict(iterations=600,depth=6,learning_rate=.04,l2_leaf_reg=5),dict(iterations=800,depth=8,learning_rate=.03,l2_leaf_reg=10)],
 'Jsc':[dict(iterations=400,depth=4,learning_rate=.05,l2_leaf_reg=5),dict(iterations=600,depth=6,learning_rate=.04,l2_leaf_reg=5),dict(iterations=800,depth=8,learning_rate=.03,l2_leaf_reg=10)],
 'FF':[dict(n_estimators=300,max_depth=12,min_samples_leaf=3,max_features=.8),dict(n_estimators=400,max_depth=None,min_samples_leaf=2,max_features=1.0),dict(n_estimators=400,max_depth=None,min_samples_leaf=1,max_features=.8)],
 'PCE':[dict(n_estimators=300,num_leaves=15,min_child_samples=15,learning_rate=.04),dict(n_estimators=500,num_leaves=31,min_child_samples=12,learning_rate=.03),dict(n_estimators=700,num_leaves=47,min_child_samples=8,learning_rate=.025)]}
ALGO = {'Voc':'CatBoost','Jsc':'CatBoost','FF':'RandomForest','PCE':'LightGBM'}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def make_model(target, params, threads):
    if target in ('Voc','Jsc'):
        return CatBoostRegressor(loss_function='RMSE',random_seed=SEED,verbose=False,allow_writing_files=False,thread_count=threads,**params)
    if target=='FF':
        return RandomForestRegressor(random_state=SEED,n_jobs=threads,**params)
    return LGBMRegressor(objective='regression',random_state=SEED,n_jobs=threads,verbosity=-1,**params)

def weights(g):
    _, inv, counts = np.unique(g,return_inverse=True,return_counts=True)
    return len(g)/(len(counts)*counts[inv])

def predict(model,x):
    return np.asarray(model.predict(x),dtype=float).reshape(-1)

def fit(target, params, x, y, a, train, threads):
    m=make_model(target,params,threads)
    m.fit(x.iloc[train],y[train],sample_weight=weights(a[train]))
    return m

def score(y,p):
    if not np.isfinite(p).all(): raise ValueError('Nonfinite prediction')
    return dict(R2=float(r2_score(y,p)),RMSE=float(np.sqrt(mean_squared_error(y,p))),MAE=float(mean_absolute_error(y,p)),Spearman=float(spearmanr(y,p)[0]) if np.ptp(y)>0 and np.ptp(p)>0 else np.nan)

def splits(mode, idx, group, n):
    if mode=='random':
        it=KFold(n_splits=n,shuffle=True,random_state=SEED).split(idx)
    else:
        it=GroupKFold(n_splits=n).split(idx,groups=group[idx])
    for tr,te in it:
        tr,te=idx[tr],idx[te]
        if mode!='random' and set(group[tr]) & set(group[te]): raise RuntimeError('Group leakage')
        yield tr,te

def load(data):
    ds={k:pd.read_csv(data/v).sort_values(ID).reset_index(drop=True) for k,v in FILES.items()}
    d=ds['Original']
    assert len(d)==1405 and d[ID].is_unique and d.Abs_Material_ID.nunique()==74
    assert not d[META+RAW24].isna().any().any()
    assert set(d.Abs_Family)==set(FAMILIES)
    for k,v in ds.items():
        pd.testing.assert_frame_equal(d[META+RAW24],v[META+RAW24],check_dtype=False,check_exact=True)
        assert np.isfinite(v[RAW24+TARGETS].to_numpy(dtype=float)).all(),k
    mf=pd.read_csv(data/'Run32_pair_manifest.csv').sort_values(ID).reset_index(drop=True)
    pd.testing.assert_frame_equal(d[[ID,'Abs_Family','Abs_Material_ID']],mf[[ID,'Abs_Family','Abs_Material_ID']])
    for c,n in [('Both_physical_pass',1319),('Strict_pass',1290),('P1_Physical_screen_pass',1394)]:
        assert pd.api.types.is_bool_dtype(mf[c]) and mf[c].sum()==n,(c,mf[c].sum())
    assert (mf.Strict_pass == (mf.Both_physical_pass & mf.P0_PCE_reproduced)).all()
    assert (mf.Both_physical_pass==(mf.P0_Physical_screen_pass & mf.P1_Physical_screen_pass)).all()
    x=d[RAW24].astype(float).copy()
    for f in FAMILIES:x['Abs_Family_'+f]=(d.Abs_Family==f).astype(float)
    assert list(x)==FEATURES
    return ds,d,mf,x

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parent/'data')
    parser.add_argument('--output',type=Path,default=None)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--smoke',action='store_true',help='Small PCE-only pipeline test, not publication results')
    parser.add_argument('--skip-models',action='store_true',help='Do not save fold models (Run34 will need retraining)')
    args=parser.parse_args()
    out=args.output or Path(__file__).resolve().parent/('Run44_SMOKE' if args.smoke else 'Run44_outputs')
    out.mkdir(parents=True,exist_ok=False) # Never overwrite earlier experiment.
    ds,d,mf,x=load(args.data)
    a=d.Abs_Material_ID.to_numpy(str)
    groups={'random':a,'absorber':a,'transport_pair':(d.ETL_Material_ID.astype(str)+'|'+d.HTL_Material_ID.astype(str)).to_numpy(str)}
    modes=['absorber'] if args.smoke else list(groups)
    old=pd.read_csv(args.data/'Run33_Fold_Map.csv').sort_values(ID).reset_index(drop=True)
    pd.testing.assert_frame_equal(d[[ID,'Abs_Family','Abs_Material_ID','ETL_Material_ID','HTL_Material_ID']],old[[ID,'Abs_Family','Abs_Material_ID','ETL_Material_ID','HTL_Material_ID']])
    folds={}
    for mode in modes:
        v=old[mode+'_fold'].to_numpy()
        assert set(v)==set(range(1,6))
        folds[mode]=[(np.flatnonzero(v!=k),np.flatnonzero(v==k)) for k in range(1,6)]
        for tr,te in folds[mode]:
            assert len(tr) and len(te)
            if mode!='random': assert not (set(groups[mode][tr]) & set(groups[mode][te]))
    foldmap=d[[ID,'Abs_Family','Abs_Material_ID','ETL_Material_ID','HTL_Material_ID']].copy()
    for mode,fs in folds.items():
        f=np.zeros(len(d),int)
        for i,(_,te) in enumerate(fs,1):f[te]=i
        assert (f>0).all()
        foldmap[mode+'_fold']=f
    foldmap.to_csv(out/'Run44_Fold_Map.csv',index=False)
    mf.to_csv(out/'Run44_Pair_Manifest.csv',index=False)
    subsets={'Matched':np.ones(len(d),bool),'BothPhysical':mf.Both_physical_pass.to_numpy(bool),'Strict':mf.Strict_pass.to_numpy(bool)}
    metadata={'status':'running','smoke':args.smoke,'seed':SEED,'features':FEATURES,'algorithms':ALGO,'grid':GRID,'outer_folds':5,'inner_folds':3,'modes':modes,'weights':'balanced absorber weights recomputed on each fit for ALL protocols','inner_metric':'mean unweighted MSE across inner folds','subset_selection':'outcome-conditioned diagnostic; not blind prospective filter','source_sha256':{p.name:sha(p) for p in [args.data/v for v in FILES.values()]+[args.data/'Run32_pair_manifest.csv',args.data/'Run33_Fold_Map.csv']},'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'catboost':catboost.__version__,'lightgbm':lightgbm.__version__,'joblib':joblib.__version__}}
    (out/'Run44_Metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    metrics=[]; oof=[]; tuning=[]; model_index=[]; summaries=[]; lc=[]
    models=out/'models';models.mkdir()
    start=time.time()
    for subset,mask in subsets.items():
        if args.smoke and subset!='Matched':continue
        targets=(['PCE'] if args.smoke or subset!='Matched' else TARGETS)
        for mode in modes:
            # inherited fold assignments allow comparisons on identical test rows
            fs=[(tr[mask[tr]],te[mask[te]]) for tr,te in folds[mode]]
            for target in targets:
                for label,df in ds.items():
                    y=df[target].to_numpy(float);pred=np.full(len(d),np.nan)
                    for k,(tr,te) in enumerate(fs,1):
                        assert len(tr)>0 and len(te)>0
                        grid=GRID[target][:1] if args.smoke else GRID[target]
                        inner=list(splits(mode,tr,groups[mode],3))
                        losses=[]
                        for j,params in enumerate(grid):
                            ms=[]
                            for it,iv in inner:
                                model=fit(target,params,x,y,a,it,args.threads)
                                ms.append(mean_squared_error(y[iv],predict(model,x.iloc[iv])))
                            losses.append(float(np.mean(ms)))
                            tuning.append(dict(Subset=subset,Protocol=mode,Dataset=label,Target=target,Fold=k,Candidate=j,Inner_MSE=losses[-1],Params=json.dumps(params,sort_keys=True)))
                        j=int(np.argmin(losses));model=fit(target,grid[j],x,y,a,tr,args.threads)
                        p=predict(model,x.iloc[te]);pred[te]=p
                        ident=dict(Subset=subset,Protocol=mode,Dataset=label,Target=target,Fold=k)
                        metrics.append(dict(**ident,Algorithm=ALGO[target],Train_N=len(tr),Test_N=len(te),Train_Absorbers=len(set(a[tr])),Test_Absorbers=len(set(a[te])),Absorber_overlap=len(set(a[tr])&set(a[te])),Split_group_overlap=len(set(groups[mode][tr])&set(groups[mode][te])),Candidate=j,**score(y[te],p)))
                        oof.extend(dict(**ident,Master_Row_ID=d.iloc[i][ID],Abs_Material_ID=a[i],Observed=y[i],Predicted=v) for i,v in zip(te,p))
                        if not args.skip_models and subset=='Matched' and not args.smoke:
                            path=models/('%s_%s_%s_fold%d.joblib'%(mode,label,target,k))
                            joblib.dump(model,path)
                            model_index.append(dict(**ident,Algorithm=ALGO[target],Path=str(path.relative_to(out)),Params=json.dumps(grid[j],sort_keys=True),SHA256=sha(path)))
                    assert np.isfinite(pred[mask]).all() and np.isnan(pred[~mask]).all()
                    sc=score(y[mask],pred[mask]);summaries.append(dict(Subset=subset,Protocol=mode,Dataset=label,Target=target,Algorithm=ALGO[target],N=int(mask.sum()),Absorbers=len(set(a[mask])),**sc))
                    print(subset,mode,target,label,sc,flush=True)
                    for name,rows in [('OOF',oof),('Fold_Metrics',metrics),('Inner_Tuning',tuning),('Summary',summaries),('Model_Manifest',model_index)]:
                        pd.DataFrame(rows).to_csv(out/('Run44_'+name+'.csv'),index=False)
    if not args.smoke:
        # Fixed middle-grid model, nested increasing train-group prefixes, same untouched outer test sets.
        # This is a separate diagnostic, not the tuned-CV score.
        for k,(tr,te) in enumerate(folds['absorber'],1):
            g=np.unique(a[tr]);g=np.random.RandomState(SEED+k).permutation(g)
            for frac in [.25,.50,.75,1.0]:
                n=max(1,int(np.ceil(len(g)*frac)));idx=tr[np.isin(a[tr],g[:n])]
                for label,df in ds.items():
                    y=df.PCE.to_numpy(float);model=fit('PCE',GRID['PCE'][1],x,y,a,idx,args.threads)
                    lc.append(dict(Fold=k,Dataset=label,Fraction=frac,Train_N=len(idx),Train_Absorbers=n,Test_N=len(te),**score(y[te],predict(model,x.iloc[te]))))
        pd.DataFrame(lc).to_csv(out/'Run44_Learning_Curve.csv',index=False)
    s=pd.DataFrame(summaries)
    delta=s.pivot(index=['Subset','Protocol','Target'],columns='Dataset',values=['R2','RMSE','MAE']).reset_index()
    delta.columns=['_'.join(str(v) for v in c if v) if isinstance(c,tuple) else c for c in delta.columns]
    for metric in ['R2','RMSE','MAE']:
        delta[metric+'_P1_minus_P0']=delta[metric+'_P1']-delta[metric+'_P0']
        delta[metric+'_P0_minus_Original']=delta[metric+'_P0']-delta[metric+'_Original']
    delta.to_csv(out/'Run44_Paired_Contrasts.csv',index=False)
    metadata.update(status='complete',elapsed_seconds=time.time()-start,summary_rows=len(s),oof_rows=len(oof))
    (out/'Run44_Metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('COMPLETE',out,flush=True)

if __name__=='__main__': main()
