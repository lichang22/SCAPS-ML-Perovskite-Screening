#!/usr/bin/env python3
"""Evidence-screened PCE sensitivity and optional fully documented provenance ablation.
Fixed model settings, common test rows, same-size controls. Not a reconstruction of historical provenance.
"""
import argparse,json,hashlib,platform
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold,GroupKFold
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from scipy.stats import spearmanr
from lightgbm import LGBMRegressor
import lightgbm,sklearn
ROOT=Path(__file__).resolve().parent
SEED=42
LAYERS=['Abs','ETL','HTL'];FIXED=['Eg_eV','Chi_eV','Eps_r','mu_n','mu_p'];KEY=['Layer','Material_ID','ParamSet_ID'];FAMILIES=['A3BX','A3BX3','ABX3']
FEATURES=[f'{l}_{n}' for l in LAYERS for n in ['Thickness_nm',*FIXED,'log10_'+('ND' if l=='ETL' else 'NA'),'log10_Nt']]+['Abs_Family_'+f for f in FAMILIES]
PARAMS=dict(n_estimators=500,num_leaves=31,min_child_samples=12,learning_rate=.03,objective='regression',random_state=42,verbosity=-1)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(a):
    d=pd.read_csv(a.database);p=pd.read_csv(a.audit);r=pd.read_csv(a.review,keep_default_na=False);assert len(d)==10011 and len(p)==152 and not p.duplicated(KEY).any() and not r.duplicated(KEY).any();assert not d.duplicated().any()
    assert set(p[KEY].itertuples(index=False,name=None))==set(r[KEY].itertuples(index=False,name=None))
    r['strict_confirmed']=r.Historical_origin_confirmed.str.strip().str.upper().eq('YES')
    evidence=['Historical_source_evidence']+[c+'_source_and_location' for c in ['Eg','Chi','Eps','mu_n','mu_p']]
    if (r.strict_confirmed & ~r[evidence].apply(lambda x:x.astype(str).str.strip().ne('')).all(axis=1)).any():raise ValueError('Confirmed profile lacks source/location for one or more parameters or historical source')
    p=p.merge(r[KEY+['strict_confirmed']],on=KEY,validate='one_to_one');d.insert(0,'Database_Row_1based',np.arange(1,len(d)+1));coverage=[]
    for l in LAYERS:
        names={c:l+'_'+c for c in ['Material_ID','ParamSet_ID',*FIXED]};q=p[p.Layer==l].copy();check=d[list(names.values())].drop_duplicates().rename(columns={v:k for k,v in names.items()}).merge(q,on=KEY[1:],validate='one_to_one',suffixes=('_db','_audit'),how='outer',indicator=True);assert check._merge.eq('both').all()
        for c in FIXED:assert np.allclose(check[c+'_db'],check[c+'_audit'],rtol=1e-9,atol=1e-12),f'{l} {c} mismatch'
        cols=['Literature_verification_status','strict_confirmed'];q=q[KEY[1:]+cols].rename(columns={**names,**{c:l+'_'+c for c in cols}});d=d.merge(q,on=[names[c] for c in KEY[1:]],how='left',sort=False,validate='many_to_one');assert not d[l+'_strict_confirmed'].isna().any()
        for c,h in p[p.Layer==l].groupby('Literature_verification_status'):coverage.append({'Layer':l,'Status':c,'Profiles':len(h),'Configurations':int(d[l+'_Literature_verification_status'].eq(c).sum())})
    assert np.array_equal(d.Database_Row_1based,np.arange(1,len(d)+1));x=d[FEATURES[:24]].astype(float).copy()
    for f in FAMILIES:x['Abs_Family_'+f]=(d.Abs_Family==f).astype(float)
    assert list(x)==FEATURES and np.isfinite(x).all().all() and np.isfinite(d.PCE).all()
    direct={l:d[l+'_Literature_verification_status'].eq('Direct comparison; provenance unconfirmed').to_numpy() for l in LAYERS};broad={l:direct[l]|d[l+'_Literature_verification_status'].eq('Existing SI comparison; recheck pending').to_numpy() for l in LAYERS};strict=np.logical_and.reduce([d[l+'_strict_confirmed'].to_numpy(bool) for l in LAYERS]);masks={'Abs_direct_comparison':direct['Abs'],'Abs_direct_or_SI_comparison':broad['Abs'],'All_layers_confirmed_origin':strict}
    counts=[]
    for n,m in {'Full_database':np.ones(len(d),bool),**masks,'All_layers_direct_comparison':np.logical_and.reduce(list(direct.values())),'All_layers_direct_or_SI_comparison':np.logical_and.reduce(list(broad.values()))}.items():
        h=d.loc[m];counts.append(dict(Subset=n,N=len(h),Absorbers=h.Abs_Material_ID.nunique(),Transport_pairs=h[['ETL_Material_ID','HTL_Material_ID']].drop_duplicates().shape[0],Families=h.Abs_Family.nunique()))
    return d,x,masks,pd.DataFrame(coverage),pd.DataFrame(counts)

def score(y,p):
    return {'R2':float(r2_score(y,p)) if len(y)>1 and np.ptp(y)>0 else np.nan,'RMSE':float(np.sqrt(mean_squared_error(y,p))),'MAE':float(mean_absolute_error(y,p)),'MBE':float(np.mean(p-y)),'Spearman':float(spearmanr(y,p).statistic) if len(y)>1 and np.ptp(y)>0 and np.ptp(p)>0 else np.nan}

def fit(x,y,g,tr,te,threads):
    _,inv,c=np.unique(g[tr],return_inverse=True,return_counts=True);w=len(tr)/(len(c)*c[inv]);m=LGBMRegressor(**PARAMS,n_jobs=threads);m.fit(x.iloc[tr],y[tr],sample_weight=w);p=m.predict(x.iloc[te]);assert np.isfinite(p).all();return p

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--database',type=Path,default=ROOT/'data/SCAPS_ML_Master_Dataset_v1.csv');ap.add_argument('--audit',type=Path,default=ROOT/'data/Dataset_S2_provenance_AUDIT_DRAFT.csv');ap.add_argument('--review',type=Path,default=ROOT/'data/Provenance_review_template.csv');ap.add_argument('--output',type=Path,default=ROOT/'Run39_outputs');ap.add_argument('--threads',type=int,default=4);ap.add_argument('--repeats',type=int,default=5);ap.add_argument('--preflight',action='store_true');a=ap.parse_args();assert a.repeats>=1 and a.threads>=1
    d,x,masks,coverage,counts=load(a);out=a.output;out.mkdir(parents=True,exist_ok=False);coverage.to_csv(out/'Run39_Profile_Coverage.csv',index=False);counts.to_csv(out/'Run39_Subset_Coverage.csv',index=False);print(counts.to_string(index=False),flush=True)
    meta=dict(status='preflight' if a.preflight else 'running',source_sha256={str(p.name):sha(p) for p in [a.database,a.audit,a.review]},features=FEATURES,target='PCE',params=PARAMS,seed=SEED,random_size_controls=a.repeats,versions=dict(python=platform.python_version(),lightgbm=lightgbm.__version__,sklearn=sklearn.__version__),note='Evidence subsets are not verified historical provenance. Human source confirmation is required; code checks documentation fields, not authenticity. New five-fold splits, fixed hyperparameters, no retuning. Same eligible test rows per comparison; size control not matched in material composition.');(out/'Run39_Metadata.json').write_text(json.dumps(meta,indent=2));
    if a.preflight:return
    y=d.PCE.to_numpy(float);g=d.Abs_Material_ID.to_numpy(str);h=(d.ETL_Material_ID+'|'+d.HTL_Material_ID).to_numpy(str);idx=np.arange(len(d));folds={'random':list(KFold(5,shuffle=True,random_state=SEED).split(idx)),'absorber':list(GroupKFold(5).split(idx,groups=g)),'transport_pair':list(GroupKFold(5).split(idx,groups=h))};fm=pd.DataFrame({'Database_Row_1based':d.Database_Row_1based,'Abs_Material_ID':g,'Transport_pair':h});
    for mode,fs in folds.items():
        fm[mode+'_fold']=0
        for k,(_,te) in enumerate(fs,1):fm.loc[te,mode+'_fold']=k
    for n,m in masks.items():fm[n]=m
    fm.to_csv(out/'Run39_Fold_Map.csv',index=False);rows=[];oof=[];audit=[];summ=[];full_cache={};
    for sn,mask in masks.items():
        for mode,fs in folds.items():
            plan=[]
            for k,(tr,te) in enumerate(fs,1):
                trf=tr[mask[tr]];tef=te[mask[te]];groups=g if mode=='absorber' else h;assert mode=='random' or not set(groups[tr])&set(groups[te]);status='ok' if len(tef)>0 and len(trf)>=2 and (mode=='random' or len(set(groups[trf]))>=2) else ('empty_eligible_test' if len(tef)==0 else 'insufficient_eligible_training');audit.append(dict(Subset=sn,Protocol=mode,Fold=k,Train_full_N=len(tr),Train_eligible_N=len(trf),Test_eligible_N=len(tef),Train_eligible_absorbers=len(set(g[trf])),Test_eligible_absorbers=len(set(g[tef])),Status=status));plan.append((k,tr,te,trf,tef,status))
            if not mask.any() or any(s=='insufficient_eligible_training' for *_,s in plan):continue
            for k,tr,te,trf,tef,status in plan:
                if status!='ok':continue
                if (mode,k) not in full_cache:full_cache[mode,k]=fit(x,y,g,tr,te,a.threads)
                full=full_cache[mode,k][mask[te]];variants=[('Full_training',0,tr,full),('Evidence_filtered',0,trf,fit(x,y,g,trf,tef,a.threads))]
                for rep in range(1,a.repeats+1):
                    rng=np.random.default_rng(SEED+10000*list(folds).index(mode)+100*k+rep);ts=np.sort(rng.choice(tr,size=len(trf),replace=False));variants.append(('Random_size_matched',rep,ts,fit(x,y,g,ts,tef,a.threads)))
                for v,rep,train,pred in variants:
                    ident=dict(Subset=sn,Protocol=mode,Fold=k,Training=v,Repeat=rep);rows.append(dict(**ident,Train_N=len(train),Train_absorbers=len(set(g[train])),Test_N=len(tef),**score(y[tef],pred)));oof.extend(dict(**ident,Database_Row_1based=int(d.Database_Row_1based.iloc[i]),Abs_Material_ID=g[i],Observed=float(y[i]),Predicted=float(p)) for i,p in zip(tef,pred))
                print(sn,mode,k,'eligible',len(trf),len(tef),flush=True)
    pd.DataFrame(audit).to_csv(out/'Run39_Fold_Audit.csv',index=False);pd.DataFrame(rows).to_csv(out/'Run39_Fold_Metrics.csv',index=False);o=pd.DataFrame(oof);o.to_csv(out/'Run39_OOF.csv',index=False)
    if len(o):
        for k,t in o.groupby(['Subset','Protocol','Training','Repeat']):
            assert t.Database_Row_1based.is_unique and len(t)==int(masks[k[0]].sum());summ.append(dict(zip(['Subset','Protocol','Training','Repeat'],k))|dict(N=len(t),**score(t.Observed.to_numpy(),t.Predicted.to_numpy())))
        s=pd.DataFrame(summ);s.to_csv(out/'Run39_Summary.csv',index=False);metrics=['R2','RMSE','MAE','MBE','Spearman'];c=s.groupby(['Subset','Protocol','Training'])[metrics].agg(['mean','std']).reset_index();c.columns=['_'.join(str(x) for x in k if x) for k in c.columns];c.to_csv(out/'Run39_Control_Comparison.csv',index=False)
    meta.update(status='complete',strict_provenance_eligible=int(masks['All_layers_confirmed_origin'].sum()),strict_provenance_result='not feasible: no confirmed device rows' if not masks['All_layers_confirmed_origin'].any() else 'see fold audit; human review of evidence required',oof_rows=len(o));(out/'Run39_Metadata.json').write_text(json.dumps(meta,indent=2));print('COMPLETE',out)
if __name__=='__main__':main()
