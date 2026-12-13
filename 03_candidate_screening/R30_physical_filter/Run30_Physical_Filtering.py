#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only audit of Run26 predictions; no model fitting or prediction.
SQ reference embedded verbatim from Step05. Run with Python 3.10 (server).
"""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = Path('/home/cxli/yunxing88/Run26_Balanced_2M_ParamSet_Structure_Screening_outputs')
DEFAULT_OUTPUT = ROOT / 'Run30_Physical_Filtering_outputs'
EG = np.arange(6, 27, dtype=float) / 10
ETA = np.array([18.06,22.81,25.13,28.64,30.82,32.23,32.74,32.57,32.91,31.64,30.14,28.64,26.86,24.75,22.62,20.50,18.42,16.37,14.40,12.47,10.59])
GLOBAL = 33.16
EPS = 1e-9
SEED = 42
FAMILIES = ['A3BX','A3BX3','ABX3']
RAW24 = [f'{layer}_{v}' for layer, vs in [('Abs',['Thickness_nm','Eg_eV','Chi_eV','Eps_r','mu_n','mu_p','log10_NA','log10_Nt']),('ETL',['Thickness_nm','Eg_eV','Chi_eV','Eps_r','mu_n','mu_p','log10_ND','log10_Nt']),('HTL',['Thickness_nm','Eg_eV','Chi_eV','Eps_r','mu_n','mu_p','log10_NA','log10_Nt'])] for v in vs]
IDS = ['Candidate_ID','Abs_Family','Abs_Material_ID','Abs_ParamSet_ID','ETL_Material_ID','ETL_ParamSet_ID','HTL_Material_ID','HTL_ParamSet_ID','Candidate_Type']
MEANS = [t+'_Pred_Mean' for t in ['Voc','Jsc','FF','PCE']]
EXTRA = ['PCE_Pred_Std','Abs_Delta_PCE_Direct_vs_Implied','Physical_Prediction_Sanity']
REQUIRED = IDS + RAW24 + MEANS + EXTRA
RANK_COL = ['PCE_Pred_Mean','PCE_Pred_Std','Abs_Delta_PCE_Direct_vs_Implied','Candidate_ID']
RANK_ASC = [False,True,True,True]
RULE_COL = ['Rule_Eg_distance','Abs_log10_Nt','Abs_Thickness_nm','Candidate_ID']
RULE_ASC = [True,True,False,True]


def get_parts(src):
    folder = src / 'All_Candidate_Predictions_Parts' if (src/'All_Candidate_Predictions_Parts').is_dir() else src
    files = sorted(folder.glob('All_Candidate_Predictions_Part*.csv'))
    if not files:
        raise FileNotFoundError('No Run26 full prediction parts in '+str(folder))
    nums = [int(p.stem.split('Part')[-1]) for p in files]
    if nums != list(range(1,len(files)+1)):
        raise ValueError('Missing, duplicate or misnumbered parts: '+str(nums))
    for p in files:
        cols = pd.read_csv(p,nrows=0).columns.tolist()
        missing = sorted(set(REQUIRED)-set(cols))
        if missing: raise ValueError(str(p)+' missing '+str(missing))
        print('Input:',p.name,'| bytes:',p.stat().st_size,flush=True)
    return files


def boolean(s):
    z = s.astype(str).str.strip().str.lower().map({'true':True,'false':False,'1':True,'0':False,'1.0':True,'0.0':False})
    if z.isna().any(): raise ValueError('Invalid stored Physical_Prediction_Sanity flag')
    return z.to_numpy(dtype=bool)


def flags(df):
    for c in RAW24 + MEANS + EXTRA[:2]:
        df[c] = pd.to_numeric(df[c],errors='raise')
    eg,v,j,f,p = [df[c].to_numpy(dtype=float) for c in ['Abs_Eg_eV']+MEANS]
    if not np.isfinite(df[RAW24].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite input descriptors')
    if ((eg<EG[0])|(eg>EG[-1])).any(): raise ValueError('Eg outside embedded reference; no extrapolation')
    if not df['Abs_Family'].isin(FAMILIES).all(): raise ValueError('Unknown absorber family')
    old = (v>0)&(j>0)&(f>0)&(f<=100)&(p>0)
    if not np.array_equal(old,boolean(df['Physical_Prediction_Sanity'])):
        raise ValueError('Stored Run26 sanity flag differs from recomputed original rule')
    finite = np.isfinite(df[MEANS+EXTRA[:2]].to_numpy(dtype=float)).all(axis=1)
    basic = old & finite
    sq = np.interp(eg,EG,ETA)
    k = np.searchsorted(EG,1.34)
    sq_peak = np.interp(eg,np.insert(EG,k,1.34),np.insert(ETA,k,GLOBAL))
    glob = p>GLOBAL+EPS
    vgt = v>eg+EPS
    # Strict voltage condition in manuscript Section 2.4: reject >= Eg/q.
    vfail = v>=eg
    sfail = p>sq+EPS
    peakfail = p>sq_peak+EPS
    passed = basic & ~vfail & ~sfail
    df['SQ_PCE_Table1_pct'] = sq
    df['SQ_PCE_PeakAnchor_pct'] = sq_peak
    df['Delta_PCE_minus_SQ_pp'] = p-sq
    df['Flag_Voc_gt_Eg'] = vgt
    df['Flag_Voc_ge_Eg'] = vfail
    df['Flag_PCE_gt_33_16'] = glob
    df['Flag_PCE_gt_SQ'] = sfail
    df['Flag_PCE_gt_SQ_PeakAnchor'] = peakfail
    df['Pass_Physical_Filter'] = passed
    df['Rule_Eg_distance'] = np.abs(eg-1.34)
    masks = {'N':np.ones(len(df),dtype=bool),'Original_Sanity_N':old,'Basic_Finite_N':basic,'Nonfinite_N':~finite,
             'PCE_gt_33_16_N':glob,'Voc_gt_Eg_N':vgt,'Voc_ge_Eg_N':vfail,'Voc_eq_Eg_N':v==eg,
             'PCE_gt_SQ_N':sfail,'PCE_eq_SQ_within_eps_N':np.abs(p-sq)<=EPS,'Voc_and_SQ_N':vfail&sfail,
             'Voc_or_SQ_N':vfail|sfail,'PCE_gt_SQ_PeakAnchor_N':peakfail,'SQ_classification_changes_N':sfail!=peakfail,
             'PCE_gt_SQ_plus_0_10pp_N':p>sq+.1+EPS,'Within_0_10pp_SQ_N':np.abs(p-sq)<=.1+EPS,
             'Pass_Physical_N':passed,'Pass_PeakAnchor_N':basic&~vfail&~peakfail,
             'Pass_Voc_after_basic_N':basic&~vfail,'Pass_Global_after_basic_N':basic&~glob}
    return masks


def retain(pool, new, columns, ascending, n):
    if new.empty: return pool
    df = pd.concat([pool,new],ignore_index=True) if pool is not None else new
    return df.sort_values(columns,ascending=ascending,kind='mergesort').head(n).copy()


def diverse_retain(pool,new):
    if new.empty: return pool
    df = pd.concat([pool,new],ignore_index=True) if pool is not None else new
    return df.sort_values(RANK_COL,ascending=RANK_ASC,kind='mergesort').groupby('Abs_Material_ID',sort=False).head(2).copy()


def scan(files,out,chunksize=50000,expected_n=2000000,expected_basic=1936926,save_pool=False):
    rng=np.random.RandomState(SEED)
    counts={}; part_records=[]; n=0
    top=diverse=rule=random=None
    for path in files:
        part_n=part_basic=part_pass=0
        for df in pd.read_csv(path,chunksize=chunksize,low_memory=False):
            # Run26 generates consecutive, unique IDs; verify exact order across parts.
            ids=df['Candidate_ID'].astype(str)
            expected=['R26_CAND_{:07d}'.format(i) for i in range(n+1,n+len(df)+1)]
            if not np.array_equal(ids.to_numpy(),np.asarray(expected)):
                raise ValueError('Missing, duplicate or out-of-order Run26 Candidate_ID near row '+str(n+1))
            n+=len(df);part_n+=len(df)
            m=flags(df); part_basic+=int(m['Original_Sanity_N'].sum());part_pass+=int(m['Pass_Physical_N'].sum())
            for fam in ['Combined']+FAMILIES:
                family=np.ones(len(df),dtype=bool) if fam=='Combined' else df.Abs_Family.to_numpy()==fam
                for scope,base in [('All',family),('Basic',family&m['Basic_Finite_N'])]:
                    acc=counts.setdefault((fam,scope),{})
                    for key,mask in m.items(): acc[key]=acc.get(key,0)+int((base&mask).sum())
            # Independent random keys for every source row; selecting the smallest 20 among passing rows
            # gives a uniform sample without replacement and is invariant to chunk boundaries.
            df['Random_key']=rng.random_sample(len(df))
            eligible=df.loc[m['Pass_Physical_N']].copy()
            if save_pool and len(eligible):
                dest=out/'Run30_Filtered_Pool.csv.gz'
                eligible.to_csv(dest,mode='a',header=not dest.exists(),index=False,compression='gzip')
            # Exact top-K and per-absorber top-2, with deterministic ID tie breaking.
            top=retain(top,eligible.sort_values(RANK_COL,ascending=RANK_ASC).head(100),RANK_COL,RANK_ASC,100)
            diverse=diverse_retain(diverse,eligible.sort_values(RANK_COL,ascending=RANK_ASC).groupby('Abs_Material_ID',sort=False).head(2))
            rule=retain(rule,eligible.sort_values(RULE_COL,ascending=RULE_ASC).head(20),RULE_COL,RULE_ASC,20)
            random=retain(random,eligible.nsmallest(20,'Random_key'),['Random_key','Candidate_ID'],[True,True],20)
        part_records.append({'Part':path.name,'N':part_n,'Original_Sanity_N':part_basic,'Pass_Physical_N':part_pass,'Bytes':path.stat().st_size})
        print('DONE',path.name,'rows',part_n,'basic',part_basic,'pass',part_pass,'cumulative',n,flush=True)
    if n!=expected_n: raise ValueError('Expected {} rows; got {}'.format(expected_n,n))
    a=counts[('Combined','All')]
    if a['Original_Sanity_N']!=expected_basic: raise ValueError('Original sanity count mismatch: '+str(a['Original_Sanity_N']))
    if a['Basic_Finite_N']!=a['Original_Sanity_N']: print('WARNING: additional nonfinite ranking values excluded')
    rows=[]
    for (fam,scope),vals in counts.items():
        row={'Family':fam,'Scope':scope,**vals}
        for key,val in vals.items():
            if key!='N': row[key.replace('_N','_pct')]=100*val/vals['N'] if vals['N'] else np.nan
        rows.append(row)
    summary=pd.DataFrame(rows)
    summary.to_csv(out/'Run30_Filter_Summary.csv',index=False)
    pd.DataFrame(part_records).to_csv(out/'Run30_Part_Audit.csv',index=False)
    pd.DataFrame({'Eg_eV':EG,'SQ_PCE_pct':ETA}).to_csv(out/'Run30_SQ_Reference.csv',index=False)
    lists={}
    for name,df in [('Top100_PCE',top),('Top20_PCE',None if top is None else top.head(20)),('Top20_Diverse',None if diverse is None else diverse.sort_values(RANK_COL,ascending=RANK_ASC).head(20)),('Random20',random),('Rule20',rule)]:
        if df is None: df=pd.DataFrame(columns=REQUIRED)
        df=df.copy().drop(columns=['Random_key'],errors='ignore')
        df.insert(0,'Selection_Rank',np.arange(1,len(df)+1))
        df.to_csv(out/('Run30_'+name+'.csv'),index=False)
        lists[name]=set(df.Candidate_ID)
        if name!='Top100_PCE' and len(df)<20: print('WARNING: fewer than 20 candidates for',name)
    # Union for subsequent Run22 cross-check, not yet a consensus ranking.
    if top is not None and diverse is not None:
        union=pd.concat([top.head(20),diverse.sort_values(RANK_COL,ascending=RANK_ASC).head(20)]).drop_duplicates('Candidate_ID').drop(columns=['Random_key'],errors='ignore')
        union.to_csv(out/'Run30_ML_Union_For_Crosscheck.csv',index=False)
    overlap=[{'Set_A':x,'Set_B':y,'Overlap_N':len(lists[x]&lists[y])} for i,x in enumerate(lists) for y in list(lists)[i+1:]]
    pd.DataFrame(overlap).to_csv(out/'Run30_Selection_Overlap.csv',index=False)
    meta={'mode':'full','n':n,'original_sanity_n':a['Original_Sanity_N'],'reference':'Step05 Ruhle Table 1 linear interpolation, provisional 0.1 eV grid; front/rear emission reference as adopted previously','reference_doi':'10.1016/j.solener.2016.02.015','peak_anchor_sensitivity':[1.34,33.16],'voltage_pass':'Voc_Pred_Mean < Abs_Eg_eV (V/eV numeric equality)','pce_pass':'PCE_Pred_Mean <= SQ(Eg) + 1e-9 pp','random_seed':SEED,'random_method':'MT19937 independent uniform keys, smallest 20 among passing candidates','rule_order':RULE_COL,'rule_ascending':RULE_ASC,'ml_order':RANK_COL,'diverse_cap_per_absorber':2,'save_pool':save_pool,'input_files':[str(p.resolve()) for p in files],'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'numpy':np.__version__,'pandas':pd.__version__,'limitations':'Prediction-based screening only; not SCAPS validation; no Run22 prediction/cross-model consensus performed.'}
    (out/'Run30_Metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(summary.loc[summary.Family=='Combined',['Scope','N','Original_Sanity_N','Basic_Finite_N','PCE_gt_33_16_N','Voc_ge_Eg_N','PCE_gt_SQ_N','Voc_and_SQ_N','Pass_Physical_N','Pass_PeakAnchor_N']].to_string(index=False))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=DEFAULT_INPUT)
    p.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--chunksize',type=int,default=50000)
    p.add_argument('--audit-only',action='store_true')
    p.add_argument('--save-pool',action='store_true',help='Also write all passing rows as gzip CSV (large)')
    a=p.parse_args()
    files=get_parts(a.input_dir)
    if a.audit_only:
        print('HEADER AUDIT PASS; full row/ID/count checks occur during full scan. Parts:',len(files));return
    if a.chunksize<1: p.error('--chunksize must be positive')
    if a.output_dir.exists(): raise FileExistsError('Output directory exists; use --output-dir for a new run: '+str(a.output_dir))
    a.output_dir.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='Run30_tmp_',dir=str(a.output_dir.parent)))
    try:
        scan(files,tmp,chunksize=a.chunksize,save_pool=a.save_pool)
        tmp.rename(a.output_dir)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True)
        raise
    print('RUN30 COMPLETE:',a.output_dir.resolve(),flush=True)

if __name__=='__main__': main()
