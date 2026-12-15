#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run34: explain saved Run33 Matched outer-fold models; no model fitting.
Run from the Run33_Paired_Training directory on the original server.
"""
import argparse, hashlib, json, platform, time, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import joblib, sklearn, catboost, lightgbm
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

ID='Master_Row_ID'
MODES=['random','absorber','transport_pair']
DATASETS=['Original','P0','P1']
TARGETS=['Voc','Jsc','FF','PCE']
KEY=['Protocol','Dataset','Target','Fold']
GROUP=['Protocol','Dataset','Target']
FILES={'Original':'Original_Matched_1442.csv','P0':'P0_Matched_1442.csv','P1':'P1_Matched_1442.csv'}
FAMILIES=['A3BX','A3BX3','ABX3']
RAW=[f'{l}_{s}' for l in ['Abs','ETL','HTL'] for s in ['Thickness_nm','Eg_eV','Chi_eV','Eps_r','mu_n','mu_p','log10_'+('ND' if l=='ETL' else 'NA'),'log10_Nt']]
FEATURES=RAW+['Abs_Family_'+f for f in FAMILIES]
ALGOS={'Voc':'CatBoost','Jsc':'CatBoost','FF':'RandomForest','PCE':'LightGBM'}
SEED=42
REPEATS=10
BOOT=2000

def need(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def versions():
    import shap
    return dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,catboost=catboost.__version__,lightgbm=lightgbm.__version__,joblib=joblib.__version__,shap=shap.__version__)

def load(root, source):
    out=source; data=root/'data'
    meta=json.loads((out/'Run33_Metadata.json').read_text())
    need(meta['status']=='complete' and not meta['smoke'] and meta['summary_rows']==54 and meta['oof_rows']==75393,'Run33 is not complete strict run')
    need(meta['features']==FEATURES and meta['algorithms']==ALGOS and meta['outer_folds']==5 and meta['inner_folds']==3 and meta['modes']==MODES,'Run33 configuration mismatch')
    ver=versions()
    for k,v in meta['versions'].items(): need(ver[k]==v,'Version mismatch: %s: %s vs %s'%(k,ver[k],v))
    for n,h in meta['source_sha256'].items(): need(sha(data/n)==h,'Input SHA256 mismatch: '+n)
    ds={k:pd.read_csv(data/v).sort_values(ID).reset_index(drop=True) for k,v in FILES.items()}
    d=ds['Original']; cols=[ID,'Abs_Family','Abs_Material_ID','Abs_ParamSet_ID','ETL_Material_ID','ETL_ParamSet_ID','HTL_Material_ID','HTL_ParamSet_ID']+RAW
    need(len(d)==1442 and d[ID].is_unique and d.Abs_Material_ID.nunique()==74,'Input sample mismatch')
    for v in ds.values():
        pd.testing.assert_frame_equal(d[cols],v[cols],check_exact=True,check_dtype=False)
        need(np.isfinite(v[RAW+TARGETS].to_numpy(float)).all(),'Nonfinite inputs/outputs')
    x=d[RAW].astype(float).copy()
    for f in FAMILIES:x['Abs_Family_'+f]=(d.Abs_Family==f).astype(float)
    need((x[FEATURES[-3:]].sum(axis=1)==1).all(),'One-hot mismatch')
    fm=pd.read_csv(out/'Run33_Fold_Map.csv').sort_values(ID).reset_index(drop=True)
    cols2=[ID,'Abs_Family','Abs_Material_ID','ETL_Material_ID','HTL_Material_ID']
    pd.testing.assert_frame_equal(fm[cols2],d[cols2])
    for mode in MODES:
        need(set(fm[mode+'_fold'])==set(range(1,6)),'Invalid folds')
        if mode=='absorber':need(fm.groupby('Abs_Material_ID')[mode+'_fold'].nunique().max()==1,'Absorber leakage')
        if mode=='transport_pair':need(fm.groupby(['ETL_Material_ID','HTL_Material_ID'])[mode+'_fold'].nunique().max()==1,'Transport pair leakage')
    mm=pd.read_csv(out/'Run33_Model_Manifest.csv'); oo=pd.read_csv(out/'Run33_OOF.csv')
    need(len(mm)==180 and mm.Subset.eq('Matched').all() and not mm.duplicated(KEY).any(),'Model manifest mismatch')
    need(set(map(tuple,mm[KEY].to_numpy()))==set(itertools.product(MODES,DATASETS,TARGETS,range(1,6))),'Missing model keys')
    need(len(oo)==75393,'OOF total mismatch');oo=oo[oo.Subset=='Matched'].copy()
    need(len(oo)==51912 and not oo.duplicated(KEY+[ID]).any(),'Matched OOF mismatch')
    for r in mm.itertuples(index=False):
        need(r.Algorithm==ALGOS[r.Target],'Algorithm mismatch')
        p=(out/r.Path).resolve();need(p.is_relative_to(out.resolve()),'Unsafe model path');need(p.is_file(),'Missing model: '+str(p))
        need(sha(p)==r.SHA256,'Model SHA256 mismatch: '+str(p))
    print('PREFLIGHT OK: 1442 paired rows, 74 absorbers, 180 model SHA256 checks, 51912 matched OOF rows',flush=True)
    return ds,d,x,fm,mm,oo,ver

def pred(m,x):
    p=np.asarray(m.predict(x),float).reshape(-1)
    need(np.isfinite(p).all(),'Nonfinite prediction');return p

def explain(m,x,algo):
    if algo=='CatBoost':
        z=np.asarray(m.get_feature_importance(catboost.Pool(x),type='ShapValues'),float)
        v,b=z[:,:-1],z[:,-1]
    elif algo=='LightGBM':
        z=np.asarray(m.booster_.predict(x,pred_contrib=True),float)
        v,b=z[:,:-1],z[:,-1]
    else:
        import shap
        ex=shap.TreeExplainer(m,feature_perturbation='tree_path_dependent',model_output='raw')
        v=np.asarray(ex.shap_values(x),float)
        if v.ndim==3 and v.shape[-1]==1:v=v[:,:,0]
        e=np.asarray(ex.expected_value,float).reshape(-1)
        need(e.size==1,'RF expected value not scalar');b=np.full(len(x),e[0])
    need(v.shape==x.shape and b.shape==(len(x),) and np.isfinite(v).all() and np.isfinite(b).all(),'SHAP shape/finite check failed')
    return v,b

def permute(m,x,y,p,fold):
    base=r2_score(y,p);need(np.ptp(y)>0,'Constant test target; R2 undefined')
    # Identical permutations for all three paired data settings in each outer fold.
    orders=[np.random.RandomState(SEED+fold*1000+r).permutation(len(x)) for r in range(REPEATS)]
    a=x.to_numpy(copy=True);res=[]
    # Individual one-hot permutations are retained for R24 comparability; joint
    # family permutation preserves valid one-hot tuples and is reported separately.
    for name,idx in [(f,[j]) for j,f in enumerate(FEATURES)]+[('Abs_Family_joint',[24,25,26])]:
        for r,order in enumerate(orders,1):
            v=a.copy();v[:,idx]=a[order][:,idx]
            q=pred(m,pd.DataFrame(v,columns=x.columns,index=x.index))
            score=r2_score(y,q)
            res.append(dict(Feature=name,Repeat=r,Baseline_R2=base,Permuted_R2=score,Delta_R2=base-score))
    return res

def summarize(s,p,dest):
    long=s.melt(id_vars=KEY+[ID,'Abs_Material_ID'],value_vars=FEATURES,var_name='Feature',value_name='SHAP')
    long['Abs_SHAP']=long.SHAP.abs()
    sh=long.groupby(GROUP+['Feature'],sort=False).agg(N=('SHAP','size'),MeanAbsSHAP=('Abs_SHAP','mean'),MeanSignedSHAP=('SHAP','mean')).reset_index()
    sh['Rank']=sh.groupby(GROUP).MeanAbsSHAP.rank(method='min',ascending=False).astype(int)
    sh.to_csv(dest/'Run34_SHAP_Global.csv',index=False)
    sf=long.groupby(KEY+['Feature'],sort=False).agg(N=('SHAP','size'),MeanAbsSHAP=('Abs_SHAP','mean')).reset_index();sf.to_csv(dest/'Run34_SHAP_Fold.csv',index=False)
    pf=p.groupby(KEY+['Feature'],sort=False).agg(Mean_Delta_R2=('Delta_R2','mean'),Repeat_SD=('Delta_R2','std')).reset_index();pf.to_csv(dest/'Run34_Permutation_Fold.csv',index=False)
    pg=pf.groupby(GROUP+['Feature'],sort=False).agg(Folds=('Fold','size'),Mean_Delta_R2=('Mean_Delta_R2','mean'),Fold_SD=('Mean_Delta_R2','std')).reset_index()
    pg['Rank']=np.nan;ind=pg.Feature!='Abs_Family_joint';pg.loc[ind,'Rank']=pg.loc[ind].groupby(GROUP).Mean_Delta_R2.rank(method='min',ascending=False)
    pg.to_csv(dest/'Run34_Permutation_Global.csv',index=False)
    # Paired cluster bootstrap on fixed OOF SHAP values: resample absorbers,
    # preserving all matched rows. Conditional/descriptive, not retraining CI.
    changes=[];ranks=[]
    for (mode,target),q in s.groupby(['Protocol','Target'],sort=False):
        a=q[q.Dataset=='P0'].sort_values(ID);b=q[q.Dataset=='P1'].sort_values(ID);o=q[q.Dataset=='Original'].sort_values(ID)
        need(a[ID].tolist()==b[ID].tolist()==o[ID].tolist(),'Paired SHAP IDs mismatch')
        ab=np.abs(b[FEATURES].to_numpy())-np.abs(a[FEATURES].to_numpy())
        g=a.Abs_Material_ID.to_numpy();u,inv=np.unique(g,return_inverse=True)
        sums=np.zeros((len(u),len(FEATURES)));np.add.at(sums,inv,ab);counts=np.bincount(inv)
        w=np.random.RandomState(SEED).multinomial(len(u),np.full(len(u),1/len(u)),size=BOOT)
        boot=(w@sums)/(w@counts)[:,None];lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
        for j,f in enumerate(FEATURES):changes.append(dict(Protocol=mode,Target=target,Feature=f,MeanAbsSHAP_P0=np.abs(a[f]).mean(),MeanAbsSHAP_P1=np.abs(b[f]).mean(),Delta_P1_minus_P0=ab[:,j].mean(),CI95_low=lo[j],CI95_high=hi[j],Bootstrap_clusters=len(u),Bootstrap_repeats=BOOT))
        for method,tab,col in [('SHAP',sh,'MeanAbsSHAP'),('Permutation',pg,'Mean_Delta_R2')]:
            t=tab[(tab.Protocol==mode)&(tab.Target==target)&tab.Feature.isin(FEATURES)].pivot(index='Feature',columns='Dataset',values=col).reindex(FEATURES)
            for l,r in [('Original','P0'),('P0','P1'),('Original','P1')]:
                top=lambda c:set(t[c].sort_values(ascending=False,kind='mergesort').head(10).index)
                ranks.append(dict(Protocol=mode,Target=target,Method=method,Left=l,Right=r,Spearman=float(spearmanr(t[l],t[r])[0]),Top10_overlap=len(top(l)&top(r))))
    pd.DataFrame(changes).to_csv(dest/'Run34_Paired_SHAP_Changes.csv',index=False)
    pd.DataFrame(ranks).to_csv(dest/'Run34_Rank_Agreement.csv',index=False)
    # Merge descriptive P0/P1 permutation means and fold differences.
    q=pf.pivot(index=['Protocol','Target','Fold','Feature'],columns='Dataset',values='Mean_Delta_R2').reset_index();q['P1_minus_P0']=q.P1-q.P0
    q.to_csv(dest/'Run34_Paired_Permutation_Fold.csv',index=False)
    return len(sh),len(pg),len(changes)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent,help='Run33_Paired_Training directory')
    ap.add_argument('--source',type=Path,default=None,help='Run33 output directory, default root/Run33_outputs')
    ap.add_argument('--output',type=Path,default=None,help='new output directory; existing directories are never overwritten')
    ap.add_argument('--check-only',action='store_true')
    args=ap.parse_args();root=args.root.resolve();source=(args.source or root/'Run33_outputs').resolve();dest=(args.output or root/'Run34_outputs').resolve()
    ds,d,x,fm,mm,oo,ver=load(root,source)
    if args.check_only:return
    dest.mkdir(parents=True,exist_ok=False);parts=dest/'fold_parts';parts.mkdir()
    meta=dict(status='running',versions=ver,source=str(source),models=180,features=FEATURES,permutation_repeats=REPEATS,bootstrap_repeats=BOOT,SHAP='native CatBoost/LightGBM tree contributions and RF tree_path_dependent; raw regression output; outer test only',permutation='unweighted held-out R2 decrease; equal-fold mean and sample SD; shared shuffle indices across datasets; individual one-hot may be invalid; joint family separate',bootstrap='paired absorber cluster bootstrap, fixed OOF SHAP, not refitting or multiple-comparison adjusted',source_manifest_sha256=sha(source/'Run33_Model_Manifest.csv'))
    def metadata(): (dest/'Run34_Metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    metadata();start=time.time();ss=[];pp=[];aud=[]
    pd.concat([d[[ID,'Abs_Family','Abs_Material_ID']],x],axis=1).to_csv(dest/'Run34_Feature_Data.csv',index=False)
    for i,r in enumerate(mm.itertuples(index=False),1):
        ident={k:getattr(r,k) for k in KEY};fold=r.Fold;idx=np.flatnonzero(fm[r.Protocol+'_fold'].to_numpy()==fold);xt=x.iloc[idx]
        y=ds[r.Dataset][r.Target].to_numpy(float)[idx]
        q=oo[(oo.Protocol==r.Protocol)&(oo.Dataset==r.Dataset)&(oo.Target==r.Target)&(oo.Fold==fold)].set_index(ID)
        ids=d.iloc[idx][ID].tolist();need(set(ids)==set(q.index),'Test IDs mismatch');q=q.loc[ids]
        need(np.allclose(y,q.Observed,rtol=0,atol=1e-10),'Observed target mismatch')
        m=joblib.load(source/r.Path);p=pred(m,xt)
        err=float(np.max(np.abs(p-q.Predicted.to_numpy())))
        need(np.allclose(p,q.Predicted,rtol=1e-8,atol=1e-8),'Saved-model prediction mismatch '+str(ident))
        v,b=explain(m,xt,r.Algorithm);add=float(np.max(np.abs(v.sum(axis=1)+b-p)))
        need(np.allclose(v.sum(axis=1)+b,p,rtol=1e-6,atol=1e-6),'SHAP additivity mismatch '+str(ident))
        a=pd.DataFrame(v,columns=FEATURES);a.insert(0,'BaseValue',b);a.insert(0,'Predicted',p);a.insert(0,'Observed',y);a.insert(0,'Abs_Material_ID',d.iloc[idx].Abs_Material_ID.to_numpy());a.insert(0,ID,ids)
        for k in reversed(KEY):a.insert(0,k,ident[k])
        z=pd.DataFrame(permute(m,xt,y,p,fold));
        for k in reversed(KEY):z.insert(0,k,ident[k])
        audit=dict(**ident,Algorithm=r.Algorithm,N=len(idx),PredictionMaxAbsError=err,SHAPAdditivityMaxAbsError=add,ModelSHA256=r.SHA256)
        stem='%03d_%s_%s_%s_%d'%(i,r.Protocol,r.Dataset,r.Target,fold)
        a.to_csv(parts/(stem+'_shap.csv'),index=False);z.to_csv(parts/(stem+'_perm.csv'),index=False)
        ss.append(a);pp.append(z);aud.append(audit);pd.DataFrame(aud).to_csv(dest/'Run34_Model_Audit.csv',index=False)
        print('[%d/180] %s | N=%d | pred err %.3g | SHAP add err %.3g'%(i,stem,len(idx),err,add),flush=True)
        del m
    s=pd.concat(ss,ignore_index=True);p=pd.concat(pp,ignore_index=True)
    need(len(s)==51912 and not s.duplicated(KEY+[ID]).any(),'Final SHAP count mismatch')
    need(len(p)==50400 and not p.duplicated(KEY+['Feature','Repeat']).any(),'Final permutation count mismatch')
    s.to_csv(dest/'Run34_SHAP_OOF.csv',index=False);p.to_csv(dest/'Run34_Permutation_Repeats.csv',index=False)
    sh,pg,ch=summarize(s,p,dest);need((sh,pg,ch)==(972,1008,324),'Summary count mismatch')
    meta.update(status='complete',elapsed_seconds=time.time()-start,shap_oof_rows=len(s),permutation_rows=len(p),shap_global_rows=sh,permutation_global_rows=pg,paired_shap_rows=ch);metadata();print('COMPLETE',dest,flush=True)
if __name__=='__main__':main()
