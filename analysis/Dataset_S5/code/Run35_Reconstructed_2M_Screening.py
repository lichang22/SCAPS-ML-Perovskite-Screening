#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run35: reuse Run26 candidates and Run33 absorber-grouped fold ensembles.
No fitting, no changes to Run26 or Run33. Python 3.10 server environment.
Each completed part is committed atomically; --resume skips verified parts.
"""
import argparse, hashlib, json, os, platform, shutil, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib, sklearn, catboost, lightgbm
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
SOURCE=Path('/home/cxli/yunxing88/Run26_Balanced_2M_ParamSet_Structure_Screening_outputs/All_Candidate_Predictions_Parts')
FAMILIES=['A3BX','A3BX3','ABX3']
LAYERS=['Abs','ETL','HTL']
RAW24=[f'{l}_{v}' for l in LAYERS for v in ['Thickness_nm','Eg_eV','Chi_eV','Eps_r','mu_n','mu_p','log10_'+('ND' if l=='ETL' else 'NA'),'log10_Nt']]
FEATURES=RAW24+['Abs_Family_'+f for f in FAMILIES]
TARGETS=['Voc','Jsc','FF','PCE']
DATASETS=['Original','P0','P1']
GROUPS=['R24']+DATASETS
IDS=['Candidate_ID','Abs_Family']+[f'{l}_{v}' for l in LAYERS for v in ['Material_ID','ParamSet_ID']]+['Material_Triple_Seen_In_Master','Material_ParamSet_Triple_Seen_In_Master','Candidate_Type']
OLD=[f'{t}_Pred_{s}' for t in TARGETS for s in ['Mean','Std']]+[f'{t}_Fold{i}' for t in TARGETS for i in range(1,6)]+['Physical_Prediction_Sanity']
REQ=IDS+RAW24+OLD
PART_N=[250004,250003,250017,250006,250008,250008,250000,249954]
OLD_BASIC=[242427,241911,242047,242352,242145,242115,242183,241746]
OLD_PASS=[241465,241049,241155,241439,241216,241250,241205,240954]
EG=np.arange(6,27,dtype=float)/10
ETA=np.array([18.06,22.81,25.13,28.64,30.82,32.23,32.74,32.57,32.91,31.64,30.14,28.64,26.86,24.75,22.62,20.50,18.42,16.37,14.40,12.47,10.59])
EPS=1e-9
SEED=42

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def dump(p,d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')

def boolean(s):
    x=s.astype(str).str.lower().str.strip().map({'true':True,'false':False,'1':True,'0':False})
    require(not x.isna().any(),'Invalid boolean flag'); return x.to_numpy(bool)

def features(d):
    require(d.Abs_Family.isin(FAMILIES).all(),'Unknown family')
    x=d[RAW24].astype(float).copy()
    require(np.isfinite(x.to_numpy()).all(),'Nonfinite input descriptors')
    for f in FAMILIES: x['Abs_Family_'+f]=(d.Abs_Family==f).astype(float)
    return x[FEATURES]

def predict(m,x,t,threads):
    if t in ['Voc','Jsc']: y=m.predict(x,thread_count=threads)
    elif t=='PCE': y=m.predict(x,num_threads=threads)
    else:
        m.set_params(n_jobs=threads); y=m.predict(x)
    y=np.asarray(y,dtype=float).reshape(-1)
    require(len(y)==len(x) and np.isfinite(y).all(),'Invalid predictions: '+t)
    return y

def canonical_profile(d,l):
    return pd.MultiIndex.from_arrays([d[l+'_Material_ID'].astype(str),pd.to_numeric(d[l+'_ParamSet_ID'],errors='raise').astype(float)])

def get_support(d,train):
    a={}
    for l in LAYERS: a[l+'_Profile_Seen']=canonical_profile(d,l).isin(canonical_profile(train,l).unique())
    a['All_Profiles_Seen']=np.logical_and.reduce(list(a.values()))
    vals=d[RAW24].to_numpy(float); lo=train[RAW24].min().to_numpy(float); hi=train[RAW24].max().to_numpy(float)
    tol=1e-10*np.maximum(1,np.maximum(abs(lo),abs(hi)))
    a['Raw24_In_Training_Range']=((vals>=lo-tol)&(vals<=hi+tol)).all(axis=1)
    a['Matched_Support']=a['All_Profiles_Seen']&a['Raw24_In_Training_Range']
    return a

def check(a):
    files=sorted(a.candidates.glob('All_Candidate_Predictions_Part*.csv'))
    require([p.name for p in files]==[f'All_Candidate_Predictions_Part{i:02d}.csv' for i in range(1,9)],'Expected exact 8 Run26 CSV files in '+str(a.candidates))
    for p in files:
        require(set(REQ)<=set(pd.read_csv(p,nrows=0).columns),f'Missing columns in {p}')
        print('SOURCE',p.name,p.stat().st_size,flush=True)
    r=a.run33; meta=json.loads((r/'Run33_Metadata.json').read_text())
    require(meta['status']=='complete' and not meta['smoke'] and meta['summary_rows']==54 and meta['features']==FEATURES,'Run33 metadata mismatch')
    versions={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'catboost':catboost.__version__,'lightgbm':lightgbm.__version__,'joblib':joblib.__version__}
    require(versions==meta['versions'],'Runtime versions differ from Run33: '+str(versions))
    for name,h in meta['source_sha256'].items(): require(sha(a.data/name)==h,'Training data hash mismatch: '+name)
    train=pd.read_csv(a.data/'Original_Matched_1442.csv').sort_values('Master_Row_ID').reset_index(drop=True)
    require(len(train)==1442 and train.Master_Row_ID.is_unique and train.Abs_Material_ID.nunique()==74,'Training coverage mismatch')
    inputcols=['Master_Row_ID','Abs_Family']+[f'{l}_{v}' for l in LAYERS for v in ['Material_ID','ParamSet_ID']]+RAW24
    for s in ['P0','P1']:
        d=pd.read_csv(a.data/f'{s}_Matched_1442.csv').sort_values('Master_Row_ID').reset_index(drop=True)
        pd.testing.assert_frame_equal(train[inputcols],d[inputcols],check_dtype=False,check_exact=True)
    x=features(train); lookup=pd.Series(np.arange(len(train)),index=train.Master_Row_ID)
    fm=pd.read_csv(r/'Run33_Fold_Map.csv').set_index('Master_Row_ID').loc[train.Master_Row_ID]
    require(np.array_equal(fm.Abs_Material_ID.to_numpy(),train.Abs_Material_ID.to_numpy()) and set(fm.absorber_fold)==set(range(1,6)),'Fold map mismatch')
    require(fm.groupby('Abs_Material_ID').absorber_fold.nunique().max()==1,'Absorber fold leakage')
    man=pd.read_csv(r/'Run33_Model_Manifest.csv'); man=man[(man.Subset=='Matched')&(man.Protocol=='absorber')].copy()
    require(len(man)==60 and not man.duplicated(['Dataset','Target','Fold']).any(),'Expected 60 distinct absorber models')
    oof=pd.read_csv(r/'Run33_OOF.csv'); oof=oof[(oof.Subset=='Matched')&(oof.Protocol=='absorber')]
    require(len(oof)==1442*12 and not oof.duplicated(['Dataset','Target','Master_Row_ID']).any(),'OOF rows invalid')
    models={}; audit=[]
    for s in DATASETS:
        for t in TARGETS:
            models[s,t]=[]
            for i in range(1,6):
                rows=man[(man.Dataset==s)&(man.Target==t)&(man.Fold==i)]
                require(len(rows)==1,'Missing model')
                row=rows.iloc[0]; p=r/row.Path
                require(sha(p)==row.SHA256,'Model hash mismatch: '+str(p))
                m=joblib.load(p); test=oof[(oof.Dataset==s)&(oof.Target==t)&(oof.Fold==i)]
                require(set(test.Master_Row_ID)==set(train.Master_Row_ID[fm.absorber_fold.to_numpy()==i]),'OOF fold IDs mismatch')
                idx=lookup.loc[test.Master_Row_ID].to_numpy(int)
                pred=predict(m,x.iloc[idx],t,a.threads); err=float(np.max(abs(pred-test.Predicted.to_numpy(float))))
                require(err<1e-7,'OOF prediction mismatch: '+str(p))
                models[s,t].append(m); audit.append(dict(Dataset=s,Target=t,Fold=i,Path=row.Path,SHA256=row.SHA256,OOF_N=len(test),MaxAbsError=err))
    print(f'PREFLIGHT OK: 8 candidate parts; 1442 paired rows; 60 models; {len(oof)} OOF rows; max error {max(x["MaxAbsError"] for x in audit):.3g}',flush=True)
    return files,train,models,pd.DataFrame(audit),versions

def evaluate(d,train,models,threads,save_folds=False):
    require(not d[IDS].isna().any().any(),'Missing candidate identifiers')
    x=features(d); eg=d.Abs_Eg_eV.to_numpy(float)
    # Run26 excluded master rows; independently verify against the matched training inputs.
    h=pd.util.hash_pandas_object(x[RAW24],index=False).to_numpy()
    ht=pd.util.hash_pandas_object(train[RAW24].astype(float),index=False).to_numpy()
    hit=np.isin(h,ht)
    if hit.any():
        require(x.loc[hit,RAW24].merge(train[RAW24].astype(float),on=RAW24,how='inner').empty,'Exact matched training configuration found in candidate pool')
    require(((eg>=EG[0])&(eg<=EG[-1])).all(),'Eg outside SQ grid; no extrapolation')
    sq=np.interp(eg,EG,ETA); k=np.searchsorted(EG,1.34)
    sqpeak=np.interp(eg,np.insert(EG,k,1.34),np.insert(ETA,k,33.16))
    values={'SQ_PCE_Table1_pct':sq,'SQ_PCE_PeakAnchor_pct':sqpeak,**get_support(d,train)}
    for s in GROUPS:
        matrices={}
        for t in TARGETS:
            if s=='R24':
                mat=d[[f'{t}_Fold{i}' for i in range(1,6)]].to_numpy(float)
                avg=d[f'{t}_Pred_Mean'].to_numpy(float); sd=d[f'{t}_Pred_Std'].to_numpy(float)
                require(np.allclose(avg,mat.mean(1),atol=1e-9,rtol=1e-9) and np.allclose(sd,mat.std(1,ddof=1),atol=1e-9,rtol=1e-9),'Stored R24 ensemble mismatch')
            else:
                mat=np.column_stack([predict(m,x,t,threads) for m in models[s,t]])
                avg=mat.mean(1); sd=mat.std(1,ddof=1)
            require(np.isfinite(mat).all(),'Nonfinite fold output'); matrices[t]=mat
            values[f'{s}_{t}_Pred_Mean']=avg; values[f'{s}_{t}_Pred_Std']=sd
            if save_folds:
                for j in range(5): values[f'{s}_{t}_Fold{j+1}']=mat[:,j]
        v,j,f,p=[values[f'{s}_{t}_Pred_Mean'] for t in TARGETS]
        basic=(v>0)&(j>0)&(f>0)&(f<=100)&(p>0)
        if s=='R24': require(np.array_equal(basic,boolean(d.Physical_Prediction_Sanity)),'Old sanity flags differ')
        vf=v>=eg; sf=p>sq+EPS; pf=p>sqpeak+EPS
        values[f'{s}_Basic']=basic; values[f'{s}_Voc_Flag']=vf; values[f'{s}_SQ_Flag']=sf; values[f'{s}_Any_Flag']=vf|sf
        values[f'{s}_Pass_Physical']=basic&~vf&~sf; values[f'{s}_Pass_PeakAnchor']=basic&~vf&~pf
        vv,jj,ff,pp=[matrices[t] for t in TARGETS]
        values[f'{s}_All5_Pass']=((vv>0)&(vv<eg[:,None])&(jj>0)&(ff>0)&(ff<=100)&(pp>0)&(pp<=sq[:,None]+EPS)).all(1)
        values[f'{s}_PCE_Implied']=v*j*f/100
        values[f'{s}_Abs_PCE_Inconsistency']=abs(p-v*j*f/100)
        values[f'{s}_PCE_minus_SQ']=p-sq
    values['Common_Pass_Physical']=np.logical_and.reduce([values[f'{s}_Pass_Physical'] for s in GROUPS])
    values['P0_P1_Common_Pass']=values['P0_Pass_Physical']&values['P1_Pass_Physical']
    values['Delta_PCE_P1_minus_P0']=values['P1_PCE_Pred_Mean']-values['P0_PCE_Pred_Mean']
    return pd.concat([d[IDS+RAW24].reset_index(drop=True),pd.DataFrame(values)],axis=1)

def rankcols(s): return [f'{s}_PCE_Pred_Mean',f'{s}_PCE_Pred_Std',f'{s}_Abs_PCE_Inconsistency','Candidate_ID']
def rank(d,s): return d.sort_values(rankcols(s),ascending=[False,True,True,True],kind='mergesort')
def diverse(d,s): return rank(d,s).groupby('Abs_Material_ID',sort=False).head(2)
def combine(old,new,fun): return fun(pd.concat([old,new],ignore_index=True) if old is not None else new)

def selectors():
    result={}
    for s in GROUPS:
        result[f'{s}_Top100_All']=(lambda d,s=s:d[d[f'{s}_Pass_Physical']],lambda d,s=s:rank(d,s).head(100))
        result[f'{s}_Top100_Supported']=(lambda d,s=s:d[d.Matched_Support&d[f'{s}_Pass_Physical']],lambda d,s=s:rank(d,s).head(100))
        result[f'{s}_Diverse_Supported']=(lambda d,s=s:d[d.Matched_Support&d[f'{s}_Pass_Physical']],lambda d,s=s:diverse(d,s))
        result[f'{s}_Diverse_Common']=(lambda d:d[d.Matched_Support&d.Common_Pass_Physical],lambda d,s=s:diverse(d,s))
    result['P1_Diverse_All5']=(lambda d:d[d.Matched_Support&d.P1_Pass_Physical&d.P1_All5_Pass],lambda d:diverse(d,'P1'))
    result['P1_Random20']=(lambda d:d[d.Matched_Support&d.P1_Pass_Physical],lambda d:d.sort_values(['Random_key','Candidate_ID']).head(20))
    result['P1_Rule20']=(lambda d:d[d.Matched_Support&d.P1_Pass_Physical],lambda d:d.sort_values(['Rule_Eg_distance','Abs_log10_Nt','Abs_Thickness_nm','Candidate_ID'],ascending=[True,True,False,True]).head(20))
    return result

def counts(d):
    records=[]; support=d.Matched_Support.to_numpy(bool)
    for fam in ['Combined']+FAMILIES:
        mask=np.ones(len(d),bool) if fam=='Combined' else d.Abs_Family.to_numpy()==fam
        for scope,b in [('All',mask),('Supported',mask&support)]:
            for s in GROUPS:
                basic=d[f'{s}_Basic'].to_numpy(bool); vf=d[f'{s}_Voc_Flag'].to_numpy(bool); sf=d[f'{s}_SQ_Flag'].to_numpy(bool)
                r=dict(Family=fam,Scope=scope,Dataset=s,N=int(b.sum()),Basic_N=int((b&basic).sum()),Voc_Flag_All_N=int((b&vf).sum()),SQ_Flag_All_N=int((b&sf).sum()),Voc_Flag_Basic_N=int((b&basic&vf).sum()),SQ_Flag_Basic_N=int((b&basic&sf).sum()),Both_Flag_Basic_N=int((b&basic&vf&sf).sum()),Any_Flag_Basic_N=int((b&basic&(vf|sf)).sum()),Physical_Pass_N=int((b&d[f'{s}_Pass_Physical']).sum()),PeakAnchor_Pass_N=int((b&d[f'{s}_Pass_PeakAnchor']).sum()),All5_Pass_N=int((b&d[f'{s}_All5_Pass']&d[f'{s}_Pass_Physical']).sum()),Common_Pass_N=int((b&d.Common_Pass_Physical).sum()))
                records.append(r)
    return pd.DataFrame(records)

def transitions(d):
    r=[]
    for fam in ['Combined']+FAMILIES:
        f=np.ones(len(d),bool) if fam=='Combined' else d.Abs_Family.to_numpy()==fam
        for scope,b in [('All',f),('Supported',f&d.Matched_Support)]:
            for left,right in [('R24','Original'),('Original','P0'),('P0','P1')]:
                l=d[left+'_Pass_Physical'].to_numpy(bool); t=d[right+'_Pass_Physical'].to_numpy(bool)
                delta=d[right+'_PCE_Pred_Mean']-d[left+'_PCE_Pred_Mean']
                r.append(dict(Family=fam,Scope=scope,Left=left,Right=right,N=int(b.sum()),Both_Pass_N=int((b&l&t).sum()),Left_Only_N=int((b&l&~t).sum()),Right_Only_N=int((b&~l&t).sum()),Neither_Pass_N=int((b&~l&~t).sum()),Sum_PCE_Delta=float(delta[b].sum())))
    return pd.DataFrame(r)

def do_part(i,path,start,a,train,models,config):
    out=a.output/f'part{i:02d}'; tmp=a.output/f'part{i:02d}.partial'
    if out.exists():
        require(a.resume,'Existing part; use --resume')
        rec=json.loads((out/'audit.json').read_text()); require(rec['config']==config and rec['N']==PART_N[i-1],'Part metadata mismatch')
        for name,h in rec['outputs_sha256'].items(): require(sha(out/name)==h,'Part output hash mismatch: '+name)
        print('SKIP verified part',i,flush=True); return rec
    if tmp.exists():
        # Preserve interrupted data rather than delete or overwrite it.
        tmp.rename(a.output/f'part{i:02d}.partial.{time.time_ns()}')
    tmp.mkdir(); pools={}; summaries=[]; trans=[]; n=basic=passed=0; support_counts={}; sel=selectors()
    rng=np.random.RandomState(SEED); rng.random_sample(start) # same sequence as Run30, independent of chunk size
    for c in pd.read_csv(path,usecols=REQ,chunksize=a.chunksize,low_memory=False):
        c=c.reset_index(drop=True); expected=np.asarray([f'R26_CAND_{j:07d}' for j in range(start+n+1,start+n+len(c)+1)])
        require(np.array_equal(c.Candidate_ID.to_numpy(),expected),'Candidate ID mismatch at '+str(start+n+1))
        d=evaluate(c,train,models,a.threads,a.save_folds); n+=len(d)
        d['Random_key']=rng.random_sample(len(d)); d['Rule_Eg_distance']=abs(d.Abs_Eg_eV-1.34)
        basic+=int(d.R24_Basic.sum()); passed+=int(d.R24_Pass_Physical.sum())
        for col in ['Abs_Profile_Seen','ETL_Profile_Seen','HTL_Profile_Seen','All_Profiles_Seen','Raw24_In_Training_Range','Matched_Support']:
            support_counts[col]=support_counts.get(col,0)+int(d[col].sum())
        summaries.append(counts(d)); trans.append(transitions(d))
        for name,(filterfn,rankfn) in sel.items(): pools[name]=combine(pools.get(name),rankfn(filterfn(d)),rankfn)
        # Candidate descriptors are in the immutable Run26 sources, joined by Candidate_ID.
        cols=['Candidate_ID']+[z for z in d.columns if z not in IDS+RAW24+['Random_key','Rule_Eg_distance']]
        f=tmp/'predictions.csv.gz'; d[cols].to_csv(f,index=False,mode='a',header=not f.exists(),compression={'method':'gzip','compresslevel':1})
        print(f'Part {i:02d}/08 | {n:,}/{PART_N[i-1]:,} | P1 pass (chunk) {int(d.P1_Pass_Physical.sum()):,}',flush=True)
    require((n,basic,passed)==(PART_N[i-1],OLD_BASIC[i-1],OLD_PASS[i-1]),'Run26/30 part counts mismatch: '+str((n,basic,passed)))
    pd.concat(summaries).groupby(['Family','Scope','Dataset'],as_index=False).sum(numeric_only=True).to_csv(tmp/'counts.csv',index=False)
    pd.concat(trans).groupby(['Family','Scope','Left','Right'],as_index=False).sum(numeric_only=True).to_csv(tmp/'transitions.csv',index=False)
    for name,d in pools.items(): d.to_csv(tmp/(name+'.csv'),index=False)
    rec=dict(Part=i,N=n,R24_Basic_N=basic,R24_Pass_N=passed,config=config,**support_counts)
    rec['outputs_sha256']={p.name:sha(p) for p in tmp.iterdir() if p.is_file()}
    dump(tmp/'audit.json',rec); tmp.rename(out); print('PART COMPLETE',i,flush=True); return rec

def finalize(a,records,config,audit,versions):
    dirs=[a.output/f'part{i:02d}' for i in range(1,9)]
    s=pd.concat([pd.read_csv(p/'counts.csv') for p in dirs]).groupby(['Family','Scope','Dataset'],as_index=False).sum(numeric_only=True)
    for c in ['Basic_N','Physical_Pass_N','PeakAnchor_Pass_N','All5_Pass_N','Common_Pass_N','Voc_Flag_All_N','SQ_Flag_All_N']:
        s[c.replace('_N','_pct_of_N')]=100*s[c]/s.N.replace(0,np.nan)
    for c in ['Voc_Flag_Basic_N','SQ_Flag_Basic_N','Any_Flag_Basic_N']:
        s[c.replace('_N','_pct_of_Basic')]=100*s[c]/s.Basic_N.replace(0,np.nan)
    s.to_csv(a.output/'Run35_Filter_Summary.csv',index=False)
    t=pd.concat([pd.read_csv(p/'transitions.csv') for p in dirs]).groupby(['Family','Scope','Left','Right'],as_index=False).sum(numeric_only=True)
    t['Mean_Predicted_PCE_Delta_pp']=t.Sum_PCE_Delta/t.N.replace(0,np.nan); t.to_csv(a.output/'Run35_Paired_Transitions.csv',index=False)
    pd.DataFrame([{k:v for k,v in rec.items() if k not in ['config','outputs_sha256']} for rec in records]).to_csv(a.output/'Run35_Part_Audit.csv',index=False)
    audit.to_csv(a.output/'Run35_Model_Audit.csv',index=False)
    pd.DataFrame({'Eg_eV':EG,'SQ_PCE_pct':ETA}).to_csv(a.output/'Run35_SQ_Reference.csv',index=False)
    lists={}; union=[]
    for name,(_,rankfn) in selectors().items():
        d=rankfn(pd.concat([pd.read_csv(p/(name+'.csv')) for p in dirs],ignore_index=True))
        if 'Diverse' in name: d=d.head(20)
        d=d.drop(columns=['Random_key'],errors='ignore').copy(); d.insert(0,'Selection_Rank',np.arange(1,len(d)+1))
        d.to_csv(a.output/('Run35_'+name+'.csv'),index=False); lists[name]=set(d.Candidate_ID)
        if name.endswith('Diverse_Supported') or name in ['P1_Diverse_All5','P1_Random20','P1_Rule20']:
            union.append(d.assign(Selection_Group=name))
    u=pd.concat(union,ignore_index=True); u.to_csv(a.output/'Run35_SCAPS_Selection_Membership.csv',index=False)
    u=u.drop_duplicates('Candidate_ID').drop(columns=['Selection_Rank','Selection_Group']); u.to_csv(a.output/'Run35_SCAPS_Union_For_Review.csv',index=False)
    pd.DataFrame([{'Set_A':x,'Set_B':y,'Overlap_N':len(lists[x]&lists[y])} for i,x in enumerate(lists) for y in list(lists)[i+1:]]).to_csv(a.output/'Run35_Selection_Overlap.csv',index=False)
    m=dict(status='complete',candidate_rows=sum(r['N'] for r in records),models=len(audit),versions=versions,config=config,protocol='absorber-grouped five-fold ensemble, no refit',support='all 3 role/material/parameter-set pairs seen in matched dataset AND all 24 values within marginal matched training ranges; not joint in-distribution guarantee',sq='same provisional Run30 linear 0.1 eV grid; peak anchor 1.34 eV / 33.16% sensitivity; no independent rederivation',basic='positive Voc,Jsc,PCE and 0<FF<=100',physical='basic and Voc<Eg and PCE<=SQ+1e-9 pp',rank='PCE mean desc; fold sample SD asc; |direct-implied PCE| asc; Candidate_ID asc',diversity='at most 2 candidates per absorber, top 20',notes='P0/P1 matched comparison; R24 differs in sample size and training protocol. Fold SD is not calibrated uncertainty. Predictions are not SCAPS outputs. All-fold filter is sensitivity only. Union requires manual Run36 selection, not all devices must be simulated.')
    dump(a.output/'Run35_Metadata.json',m)
    print(s[(s.Family=='Combined')].to_string(index=False),flush=True)
    print('COMPLETE',a.output.resolve(),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--candidates',type=Path,default=SOURCE); p.add_argument('--run33',type=Path,default=ROOT/'Run33_outputs'); p.add_argument('--data',type=Path,default=ROOT/'data'); p.add_argument('--output',type=Path,default=ROOT/'Run35_outputs'); p.add_argument('--threads',type=int,default=4); p.add_argument('--chunksize',type=int,default=50000); p.add_argument('--check-only',action='store_true'); p.add_argument('--resume',action='store_true'); p.add_argument('--save-folds',action='store_true',help='Also save 80 fold-level predictions per row; much larger')
    a=p.parse_args(); require(a.threads>0 and a.chunksize>0,'Positive threads/chunksize required')
    with threadpool_limits(limits=a.threads):
        files,train,models,audit,versions=check(a)
        if a.check_only: return
        require(not a.output.exists() or a.resume,'Output exists; use --resume (or another --output)')
        a.output.mkdir(parents=True,exist_ok=True)
        print('Hashing eight input parts for provenance/resume checks...',flush=True)
        config={'script_sha256':sha(Path(__file__)),'input_sha256':{p.name:sha(p) for p in files},'run33_meta_sha256':sha(a.run33/'Run33_Metadata.json'),'model_manifest_sha256':sha(a.run33/'Run33_Model_Manifest.csv'),'threads':a.threads,'chunksize':a.chunksize,'save_folds':a.save_folds}
        cp=a.output/'Run35_Config.json'
        if cp.exists(): require(json.loads(cp.read_text())==config,'Resume configuration differs; use new output folder')
        else: dump(cp,config)
        records=[do_part(i,p,sum(PART_N[:i-1]),a,train,models,config) for i,p in enumerate(files,1)]
        require(sum(r['N'] for r in records)==2000000,'Candidate total mismatch'); finalize(a,records,config,audit,versions)

if __name__=='__main__': main()
