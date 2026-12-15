#!/usr/bin/env python3
"""All-layer literature numerical-agreement screening sensitivity; not historical provenance verification."""
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from lightgbm import LGBMRegressor
import lightgbm, sklearn

ROOT = Path(__file__).resolve().parent
LAYERS = ['Abs', 'ETL', 'HTL']
FIXED = ['Eg_eV','Chi_eV','Eps_r','mu_n','mu_p']
FAMILIES = ['A3BX','A3BX3','ABX3']
FEATURES = [f'{l}_{c}' for l in LAYERS for c in ['Thickness_nm', *FIXED, 'log10_'+('ND' if l=='ETL' else 'NA'), 'log10_Nt']] + ['Abs_Family_'+f for f in FAMILIES]
PARAMS = dict(n_estimators=500,num_leaves=31,min_child_samples=12,learning_rate=.03,objective='regression',random_state=42,verbosity=-1)
PROTOCOLS = ['random','absorber','transport_pair']
FILES = ['SCAPS_ML_Master_Dataset_v1.csv','Three_Layer_Five_Descriptor_Match_Candidates.csv','Three_Layer_Match_excluding_new_preprint_only.csv','Profile_Inventory_152_updated.csv','Run39_Fold_Map.csv','Run39_Metadata.json','Run39_Summary.csv']
SEED=42

def require(condition, message):
    if not condition: raise ValueError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def boolean(s):
    v=s.astype(str).str.strip().str.lower()
    require(v.isin(['true','false']).all(), f'Invalid boolean: {s.name}')
    return v.eq('true').to_numpy()

def row_mask(d, sub, name):
    require(list(d.columns)==list(sub.columns), f'{name}: schema mismatch')
    require(not sub.duplicated().any(), f'{name}: duplicate rows')
    # Full-row match, including targets: ensures identity and labels are unchanged.
    found = d.assign(_row=np.arange(len(d))).merge(sub, on=list(d.columns), how='inner', validate='one_to_one')
    require(len(found)==len(sub), f'{name}: rows do not exactly match original database')
    m=np.zeros(len(d),bool); m[found._row.to_numpy()]=True
    return m

def load(folder):
    paths={n:folder/n for n in FILES}
    meta=json.loads(paths[FILES[5]].read_text(encoding='utf-8'))
    require(meta['status']=='complete' and meta['params']==PARAMS and meta['features']==FEATURES and meta['target']=='PCE' and meta['seed']==SEED and meta['random_size_controls']==5, 'Run39 metadata differs from expected protocol')
    require(sha(paths[FILES[0]])==meta['source_sha256'][FILES[0]], 'Original database SHA256 differs from Run39; use packaged CSV unchanged')
    d=pd.read_csv(paths[FILES[0]])
    require(len(d)==10011 and not d.duplicated().any(), 'Unexpected master database rows')
    a=pd.read_csv(paths[FILES[3]])
    key=['Layer','Material_ID','ParamSet_ID']
    require(len(a)==152 and not a.duplicated(key).any(), 'Invalid profile inventory')
    p=pd.read_csv(paths[FILES[4]]).sort_values('Database_Row_1based').reset_index(drop=True)
    g=d.Abs_Material_ID.to_numpy(str); h=(d.ETL_Material_ID+'|'+d.HTL_Material_ID).to_numpy(str)
    require(np.array_equal(p.Database_Row_1based,np.arange(1,len(d)+1)), 'Run39 fold map row IDs invalid')
    require(np.array_equal(p.Abs_Material_ID,g) and np.array_equal(p.Transport_pair,h), 'Run39 fold map does not align')
    masks={'Absorber_evidence':boolean(p.Abs_direct_or_SI_comparison), 'All_layer_matched':row_mask(d,pd.read_csv(paths[FILES[1]]),'All_layer_matched'), 'Conservative_matched':row_mask(d,pd.read_csv(paths[FILES[2]]),'Conservative_matched')}
    require([int(m.sum()) for m in masks.values()]==[2592,2370,2186], 'Unexpected subset counts')
    good=np.ones(len(d),bool); conservative=good.copy(); coverage=[]
    for l in LAYERS:
        names={c:l+'_'+c for c in ['Material_ID','ParamSet_ID',*FIXED]}
        q=a[a.Layer==l].copy()
        check=d[list(names.values())].drop_duplicates().rename(columns={v:k for k,v in names.items()}).merge(q,on=key[1:],how='outer',validate='one_to_one',suffixes=('_db','_audit'),indicator=True)
        require(check._merge.eq('both').all(), f'{l}: profile key mismatch')
        for c in FIXED: require(np.allclose(check[c+'_db'],check[c+'_audit'],rtol=1e-9,atol=1e-12),f'{l} {c}: inventory mismatch')
        q=q.assign(_good=boolean(q.Five_numeric_match_any_Batch02_06), _pre=boolean(q.Batch06_only_preprint_new))
        match=d[[names[c] for c in key[1:]]].merge(q[key[1:]+['_good','_pre']].rename(columns=names),on=[names[c] for c in key[1:]],how='left',sort=False,validate='many_to_one')
        require(not match[['_good','_pre']].isna().any().any(), f'{l}: unmatched row')
        good &= match._good.to_numpy(bool); conservative &= (match._good & ~match._pre).to_numpy(bool)
        coverage.append(dict(Layer=l,Profiles=len(q),Five_parameter_match=int(q._good.sum()),Excluded_new_preprint_only=int((q._good&q._pre).sum())))
    require(np.array_equal(good,masks['All_layer_matched']) and np.array_equal(conservative,masks['Conservative_matched']), 'Candidate CSV and profile-based masks disagree')
    require(not (conservative & ~good).any(), 'Conservative is not a subset')
    x=d[FEATURES[:24]].astype(float).copy()
    require(d.Abs_Family.isin(FAMILIES).all(), 'Unknown family')
    for f in FAMILIES: x['Abs_Family_'+f]=(d.Abs_Family==f).astype(float)
    require(list(x)==FEATURES and np.isfinite(x).all().all() and np.isfinite(d.PCE).all(), 'Invalid features/targets')
    foldmap=p[['Database_Row_1based','Abs_Material_ID','Transport_pair',*[m+'_fold' for m in PROTOCOLS]]].copy()
    for s,m in masks.items(): foldmap[s]=m
    folds={}; idx=np.arange(len(d)); audit=[]
    for mode in PROTOCOLS:
        col=p[mode+'_fold'].to_numpy(); require(set(col)==set(range(1,6)),f'Invalid {mode} folds')
        groups=g if mode=='absorber' else h
        folds[mode]=[]
        for k in range(1,6):
            tr,te=idx[col!=k],idx[col==k]
            require(mode=='random' or not set(groups[tr])&set(groups[te]), f'{mode} fold {k}: group leakage')
            folds[mode].append((tr,te))
    for name,m in masks.items():
        for mode,fs in folds.items():
            groups=g if mode=='absorber' else h
            for k,(tr,te) in enumerate(fs,1):
                trf,tef=tr[m[tr]],te[m[te]]
                status='empty_eligible_test' if not len(tef) else ('ok' if len(trf)>=2 and (mode=='random' or len(set(groups[trf]))>=2) else 'insufficient_eligible_training')
                audit.append(dict(Subset=name,Protocol=mode,Fold=k,Train_full_N=len(tr),Train_eligible_N=len(trf),Test_eligible_N=len(tef),Train_eligible_absorbers=len(set(g[trf])),Test_eligible_absorbers=len(set(g[tef])),Train_eligible_transport_pairs=len(set(h[trf])),Test_eligible_transport_pairs=len(set(h[tef])),Status=status))
    counts=[]
    for n,m in {'Full_database':np.ones(len(d),bool),**masks}.items():
        counts.append(dict(Subset=n,N=int(m.sum()),Absorbers=len(set(g[m])),Transport_pairs=len(set(h[m])),Families=d.loc[m,'Abs_Family'].nunique()))
    return d,x,g,h,masks,folds,foldmap,pd.DataFrame(audit),pd.DataFrame(counts),pd.DataFrame(coverage),meta,paths

def score(y,p):
    return dict(R2=float(r2_score(y,p)) if len(y)>1 and np.ptp(y)>0 else np.nan, RMSE=float(np.sqrt(mean_squared_error(y,p))), MAE=float(mean_absolute_error(y,p)), MBE=float(np.mean(p-y)), Spearman=float(spearmanr(y,p)[0]) if len(y)>1 and np.ptp(y)>0 and np.ptp(p)>0 else np.nan)

def fit(x,y,g,tr,te,threads,params):
    _,inv,c=np.unique(g[tr],return_inverse=True,return_counts=True)
    w=len(tr)/(len(c)*c[inv]); model=LGBMRegressor(**params,n_jobs=threads)
    model.fit(x.iloc[tr],y[tr],sample_weight=w)
    pred=model.predict(x.iloc[te]); require(np.isfinite(pred).all(),'Nonfinite predictions')
    return pred

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=ROOT/'data'); ap.add_argument('--output',type=Path)
    ap.add_argument('--threads',type=int,default=4); modes=ap.add_mutually_exclusive_group(); modes.add_argument('--preflight',action='store_true'); modes.add_argument('--smoke',action='store_true'); a=ap.parse_args()
    require(a.threads>=1,'threads must be positive')
    d,x,g,h,masks,folds,fm,audit,counts,coverage,old,paths=load(a.data)
    out=a.output or ROOT/('Run41_preflight' if a.preflight else 'Run41_smoke' if a.smoke else 'Run41_outputs')
    out.mkdir(parents=True,exist_ok=False)
    def save(t,n): t.to_csv(out/('Run41_'+n+'.csv'),index=False)
    save(counts,'Subset_Coverage');save(coverage,'Profile_Coverage');save(fm,'Fold_Map');save(audit,'Fold_Audit')
    print(counts.to_string(index=False),flush=True); print(audit.groupby(['Subset','Protocol','Status']).size().to_string(),flush=True)
    params=PARAMS.copy(); repeats=5
    if a.smoke: params['n_estimators']=2; repeats=1
    meta=dict(status='preflight' if a.preflight else 'running',smoke=a.smoke,features=FEATURES,params=params,seed=SEED,random_size_controls=repeats,source_sha256={n:sha(p) for n,p in paths.items()},versions=dict(python=platform.python_version(),lightgbm=lightgbm.__version__,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__),note='Literature numerical agreement, not verified historical provenance or experimental validity. Conservative excludes the newly identified preprint-only profile, not necessarily all preprint evidence. Reuses exact Run39 folds and eligible absorber mask; comparisons use identical eligible test rows within subset, not across subsets. Random controls match training row counts, not composition. Fixed hyperparameters; no retuning.')
    def write_meta(): (out/'Run41_Metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    write_meta()
    if a.preflight: return
    require(not audit.Status.eq('insufficient_eligible_training').any(),'At least one nonempty test fold has insufficient training; see Fold_Audit. No partial pooled score reported.')
    y=d.PCE.to_numpy(float); rows=[]; oof=[]; trainmap=[]; cache={}
    for sn,mask in masks.items():
        for mode,fs in folds.items():
            for k,(tr,te) in enumerate(fs,1):
                trf,tef=tr[mask[tr]],te[mask[te]]
                if not len(tef): continue
                if (mode,k) not in cache: cache[mode,k]=fit(x,y,g,tr,te,a.threads,params)
                variants=[('Full_training',0,tr,cache[mode,k][mask[te]]),('Evidence_filtered',0,trf,fit(x,y,g,trf,tef,a.threads,params))]
                for rep in range(1,repeats+1):
                    rng=np.random.default_rng(SEED+10000*PROTOCOLS.index(mode)+100*k+rep)
                    ts=np.sort(rng.choice(tr,size=len(trf),replace=False))
                    variants.append(('Random_size_matched',rep,ts,fit(x,y,g,ts,tef,a.threads,params)))
                for v,rep,train,pred in variants:
                    ident=dict(Subset=sn,Protocol=mode,Fold=k,Training=v,Repeat=rep)
                    require(not np.intersect1d(train,te).size,'Training/test overlap')
                    rows.append(dict(**ident,Train_N=len(train),Train_absorbers=len(set(g[train])),Train_transport_pairs=len(set(h[train])),Test_N=len(tef),**score(y[tef],pred)))
                    oof.append(pd.DataFrame(dict(**ident,Database_Row_1based=tef+1,Abs_Material_ID=g[tef],Transport_pair=h[tef],Observed=y[tef],Predicted=pred)))
                    # Full/filtered memberships reconstructible from Fold_Map; store random samples explicitly.
                    if v=='Random_size_matched': trainmap.append(pd.DataFrame(dict(**ident,Database_Row_1based=train+1)))
                print(sn,mode,k,'eligible',len(trf),len(tef),flush=True)
    o=pd.concat(oof,ignore_index=True);save(o,'OOF');save(pd.DataFrame(rows),'Fold_Metrics');save(pd.concat(trainmap,ignore_index=True),'Random_Training_Rows')
    group=['Subset','Protocol','Training','Repeat']; metrics=['R2','RMSE','MAE','MBE','Spearman']; summ=[]
    for k,t in o.groupby(group):
        require(t.Database_Row_1based.is_unique and np.array_equal(np.sort(t.Database_Row_1based.to_numpy()),np.flatnonzero(masks[k[0]])+1),'OOF coverage mismatch')
        summ.append(dict(zip(group,k))|dict(N=len(t),**score(t.Observed.to_numpy(),t.Predicted.to_numpy())))
    s=pd.DataFrame(summ);save(s,'Summary')
    c=s.groupby(group[:3])[metrics].agg(['mean','std']).reset_index();c.columns=['_'.join(str(x) for x in k if x) for k in c.columns];save(c,'Control_Comparison')
    contrasts=[]
    for (sn,mode),t in s.groupby(group[:2]):
        f=t[t.Training=='Evidence_filtered'].iloc[0]; full=t[t.Training=='Full_training'].iloc[0]; r=t[t.Training=='Random_size_matched']
        for m in metrics:
            contrasts.append(dict(Subset=sn,Protocol=mode,Metric=m,Full=float(full[m]),Filtered=float(f[m]),Random_mean=float(r[m].mean()),Random_SD=float(r[m].std()),Filtered_minus_full=float(f[m]-full[m]),Filtered_minus_random_mean=float(f[m]-r[m].mean())))
    save(pd.DataFrame(contrasts),'Contrasts')
    if not a.smoke:
        previous=pd.read_csv(paths[FILES[6]]);previous=previous[previous.Subset=='Abs_direct_or_SI_comparison'].copy(); previous.Subset='Absorber_evidence'
        check=s[s.Subset=='Absorber_evidence'].merge(previous,on=group,validate='one_to_one',suffixes=('_Run41','_Run39'));require(len(check)==21,'Run39 baseline comparison incomplete')
        for m in metrics: check[m+'_difference']=check[m+'_Run41']-check[m+'_Run39']
        save(check,'Run39_Replication_Check')
        meta['max_abs_Run39_R2_difference']=float(check.R2_difference.abs().max())
    meta.update(status='complete',oof_rows=len(o),fold_metric_rows=len(rows),summary_rows=len(s));write_meta();print('COMPLETE',out,flush=True)

if __name__=='__main__': main()
