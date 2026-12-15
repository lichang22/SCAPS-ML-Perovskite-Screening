# -*- coding: utf-8 -*-
"""Run36.3 reproducible audit: Python 3.8+, numpy, pandas, scipy.
Run from any directory. Inputs are immutable; derived CSVs go into data/.
"""
from pathlib import Path
import zipfile, re, json, hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
ROOT=Path(__file__).resolve().parent.parent
IN=ROOT/'inputs'; OUT=ROOT/'data'; OUT.mkdir(exist_ok=True)
GROUPS=['R24','Original','P0','P1','Random','Rule']; MODELS=GROUPS[:4]
NUM=r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?'
def read(n): return pd.read_csv(IN/n)
def save(d,n): d.to_csv(OUT/(n+'.csv'),index=False,encoding='utf-8-sig')
def require(condition,msg):
    if not condition: raise ValueError(msg)
def parse(iv,txt,id,version):
    r={'Run_ID':id,'version':version,'IV_file_actual':iv[0],'TXT_file_actual':txt[0]}
    s,t=iv[1],txt[1]
    def field(key,text,sep):
        m=re.search(r'^\s*'+re.escape(key)+sep+'('+NUM+r')([^\r\n]*)',text,re.M)
        return (float(m.group(1)),m.group(2)) if m else (np.nan,'')
    h=re.search(r'^\s*v\(V\)\s+jtot\(mA/cm2\)[^\r\n]*',s,re.M)
    arr=[]
    if h:
        for line in s[h.end():].split('solar cell parameters deduced from calculated IV-curve:')[0].splitlines():
            f=line.split()
            if f:
                require(len(f)==11,'Unexpected JV row: '+id)
                arr.append([float(x) for x in f])
    a=np.array(arr).reshape(-1,11); n=len(a); r['N_IV']=n
    r['Vmax']=a[-1,0] if n else np.nan
    r['zero_crossing']=bool(n>1 and np.any((a[:-1,1]<=0)&(a[1:,1]>=0)))
    r['grid_valid']=bool(n>1 and np.isfinite(a).all() and abs(a[0,0])<1e-9 and (np.diff(a[:,0])>0).all())
    r['max_current_balance_abs']=float(np.max(abs(a[:,1]-a[:,2]+a[:,3]))) if n else np.nan
    defname=re.search(r'problem definition file\s*:\s*([^\r\n]+)',s)
    r['DEF_name_matches']=bool(defname and defname.group(1).strip().replace('\\','/').split('/')[-1]==id+'.def')
    power=field('Incident power on solar cell structure',s,r'\s+')[0];temp=field('Temperature',s,r'\s+')[0]
    r['working_conditions_match']=bool(abs(power-100)<.01 and abs(temp-300)<.01 and 'AM1_5G 1 sun.spe' in s and r['DEF_name_matches'])
    for k,key in [('Voc','xvalue'),('Jsc','yvalue'),('FF','zvalue'),('eta','uvalue'),('V_MPP',None),('J_MPP',None)]:
        val,suffix=field(k,s,r'\s*=\s*');r[k]=val
        if k in ['Voc','FF']: r[k+'_extrapolated']='extrapolated' in suffix.lower()
        if key: r['txt_'+k]=field(key,t,r'\s+')[0]
    v,j,f,e,vm,jm=(r[k] for k in ['Voc','Jsc','FF','eta','V_MPP','J_MPP'])
    r['PCE_error']=e-v*j*f/100; r['MPP_error']=e-vm*jm; r['Jsc_error']=j+a[0,1] if n else np.nan
    r['IV_TXT_match']=all(abs(r[k]-r['txt_'+k])<=tol for k,tol in [('Voc',2e-6),('Jsc',6e-6),('FF',6e-5),('eta',6e-5)])
    base=bool(r['grid_valid'] and r['working_conditions_match'] and r['IV_TXT_match'] and np.isfinite([v,j,f,e,vm,jm]).all() and v>0 and j>0 and 0<=f<=100 and e>=0 and 0<=vm<=r['Vmax'] and jm>=0 and abs(r['PCE_error'])<=.001 and abs(r['MPP_error'])<=.001 and abs(r['Jsc_error'])<=1e-5)
    strict=bool(base and r['zero_crossing'] and 0<=v<=r['Vmax'] and not (r['Voc_extrapolated'] or r['FF_extrapolated']))
    relaxed=bool(base and (strict or r['Voc_extrapolated'] or r['FF_extrapolated']))
    r.update(numerical_curve_pass=strict,relaxed_pass=relaxed,status='Complete metrics' if strict else 'Extrapolated' if relaxed else 'No IV data' if n==0 else 'Zero-bias only' if n==1 else 'Review required')
    return r

def archive(name,version,manifest):
    rows=[]
    with zipfile.ZipFile(IN/name) as z:
        files={Path(n).name:n for n in z.namelist() if not n.endswith('/')}
        for id in manifest.Run_ID:
            stem=id+('_V12' if version=='V12' else '_Recovery_V14')
            if stem+'.iv' not in files and version=='V14': continue
            require(stem+'.iv' in files and stem+'.txt' in files,'Missing output '+stem)
            get=lambda ext:(stem+ext,z.read(files[stem+ext]).decode('latin1'))
            rows.append(parse(get('.iv'),get('.txt'),id,version))
    return pd.DataFrame(rows)

def main():
    m=read('Run36_Simulation_manifest.csv'); g=read('Run36_Selection_membership.csv'); sq=read('Run32_adopted_SQ_reference.csv'); old=read('Run32_paired_plot_data.csv')
    require(len(m)==52 and m.Run_ID.is_unique and m.Candidate_ID.is_unique,'Manifest mismatch')
    require(all(hashlib.sha256((IN/'def'/r.DEF_File).read_bytes()).hexdigest()==r.DEF_SHA256 for r in m.itertuples()),'DEF SHA256 mismatch')
    raw=read('Run36_Raw24_audit.csv')
    require(len(raw)==1248 and raw.Match.all() and not raw.duplicated(['Run_ID','Descriptor']).any(),'Raw24 readback audit mismatch')
    require(len(g)==61 and not g.duplicated(['Group','Run_ID']).any(),'Membership mismatch')
    require(g.merge(m[['Run_ID','Candidate_ID']],on=['Run_ID','Candidate_ID']).shape[0]==61,'Candidate join mismatch')
    require(g[g.Group.isin(GROUPS)].groupby('Group').size().eq(10).all() and g[g.Group.isin(GROUPS)].Run_ID.nunique()==51,'Primary group mismatch')
    for d in [m,old]:
        require(d.Abs_Eg_eV.between(sq.Eg_eV.min(),sq.Eg_eV.max()).all(),'Eg beyond SQ reference')
    ref=np.interp(old.Abs_Eg_eV,sq.Eg_eV,sq.SQ_PCE_pct)
    require(np.allclose(ref,old.SQ_reference_pct,atol=1e-10,rtol=0),'Run32 SQ mismatch')
    for model in ['P0','P1']:
        a=old[model+'_PCE']>ref; b=old[model+'_Voc']>=old.Abs_Eg_eV
        require((a==old[model+'_PCE_above_SQ']).all() and (b==old[model+'_Voc_ge_Eg']).all() and (~(a|b)==old[model+'_Physical_screen_pass']).all(),'Run32 flag mismatch')
    v12=archive('V12.zip','V12',m); v14=archive('V14.zip','V14',m)
    require(len(v12)==52 and len(v14)==14,'Unexpected output count')
    require(set(v14.Run_ID)==set(v12.loc[~v12.numerical_curve_pass,'Run_ID']),'Recovery scope mismatch')
    all_runs=pd.concat([v12,v14],ignore_index=True); save(all_runs,'Run36_All_Attempts66')
    # Prefer V14 for the 14 prescribed recovery cases unless quality deteriorates.
    all_runs['quality']=all_runs.numerical_curve_pass.astype(int)*2+all_runs.relaxed_pass.astype(int)
    final=all_runs.sort_values(['quality','version']).drop_duplicates('Run_ID',keep='last').drop(columns='quality')
    d=m.drop(columns=['SCAPS_Status','SCAPS_Voc','SCAPS_Jsc','SCAPS_FF','SCAPS_PCE']).merge(final,on='Run_ID',validate='one_to_one')
    d=d.merge(v12[['Run_ID','status']].rename(columns={'status':'original_status'}),on='Run_ID',validate='one_to_one')
    d=d.merge(v14[['Run_ID','status']].rename(columns={'status':'recovery_status'}),on='Run_ID',how='left',validate='one_to_one')
    d['SQ_reference_pct']=np.interp(d.Abs_Eg_eV,sq.Eg_eV,sq.SQ_PCE_pct)
    require(np.allclose(d.SQ_reference_pct,d.SQ_PCE_Table1_pct,atol=1e-10,rtol=0),'Run36 SQ mismatch')
    d['PCE_strict']=d.eta.where(d.numerical_curve_pass);d['PCE_relaxed']=d.eta.where(d.relaxed_pass)
    d['PCE_minus_SQ_pp']=(d.eta-d.SQ_reference_pct).where(d.relaxed_pass)
    d['Voc_minus_Eg_V']=(d.Voc-d.Abs_Eg_eV).where(d.relaxed_pass)
    for mode,mask in [('strict',d.numerical_curve_pass),('relaxed',d.relaxed_pass)]:
        d['SQ_flag_'+mode]=(d.eta>d.SQ_reference_pct).astype('boolean').where(mask)
        d['Voc_flag_'+mode]=(d.Voc>=d.Abs_Eg_eV).astype('boolean').where(mask)
        d['Any_flag_'+mode]=d['SQ_flag_'+mode]|d['Voc_flag_'+mode]
    # Compare raw parsing to the supplied prior audit, never use placeholder manifest outputs.
    prev=read('Previous_Numerical_QC.csv'); cmp=d.merge(prev,left_on=d.Run_ID.str.replace('_P1$','',regex=True),right_on='ID',suffixes=('','_previous'),validate='one_to_one')
    require((cmp.numerical_curve_pass==cmp.numerical_curve_pass_previous).all(),'Prior QC strict disagreement')
    require(np.allclose(cmp.PCE_relaxed,cmp.PCE_with_extrapolation,equal_nan=True,atol=1e-9,rtol=0),'Prior QC PCE disagreement')
    save(d,'Run36_Final_Device_Results52'); save(d[d.numerical_curve_pass],'Run36_Strict_Results39');save(d[d.relaxed_pass],'Run36_Relaxed_Results43')
    phys=['Run_ID','Candidate_ID','Primary','Abs_Material_ID','Abs_Eg_eV','status','Voc','eta','SQ_reference_pct','PCE_minus_SQ_pp','Voc_minus_Eg_V','SQ_flag_strict','Voc_flag_strict','Any_flag_strict','SQ_flag_relaxed','Voc_flag_relaxed','Any_flag_relaxed']
    save(d[phys],'Run36_Physical_Audit')
    p=g.merge(d,on=['Run_ID','Candidate_ID'],validate='many_to_one');save(p,'Run36_Strategy_Membership61')
    stats=[]; metrics=[]
    for mode,passcol in [('strict','numerical_curve_pass'),('relaxed','relaxed_pass')]:
        for group in GROUPS+['All_primary_unique','All_unique','P1_GlobalTop_Exploratory']:
            x=d[d.Primary] if group=='All_primary_unique' else d if group=='All_unique' else p[p.Group==group]
            y=x[x[passcol]]; n=len(y); flags=int(y['Any_flag_'+mode].sum())
            stats.append(dict(mode=mode,Group=group,N_selected=len(x),N_assessed=n,N_unassessed=len(x)-n,N_flagged=flags,N_SQ_flag=int(y['SQ_flag_'+mode].sum()),N_Voc_flag=int(y['Voc_flag_'+mode].sum()),Numerical_rate_pct=100*n/len(x),Physical_flag_rate_pct=100*flags/n if n else np.nan,PCE_mean=y.eta.mean(),PCE_median=y.eta.median(),PCE_SD=y.eta.std(),PCE_min=y.eta.min(),PCE_max=y.eta.max()))
        x=d[d.Primary & d[passcol]].copy()
        require(np.isfinite(x[[m+'_PCE_Pred_Mean' for m in MODELS]]).all().all(),'Missing common prediction')
        for model in MODELS:
            pred=x[model+'_PCE_Pred_Mean']; obs=x.eta; e=pred-obs
            metrics.append(dict(mode=mode,Model=model,N=len(x),MAE_pp=abs(e).mean(),RMSE_pp=np.sqrt(np.mean(e**2)),Bias_pp=e.mean(),Spearman_rho=spearmanr(pred,obs)[0],Kendall_tau=kendalltau(pred,obs)[0],R2=1-sum(e**2)/sum((obs-obs.mean())**2)))
    st=pd.DataFrame(stats); met=pd.DataFrame(metrics); save(st,'Run36_Strategy_Statistics');save(met,'Run36_Model_Metrics')
    save(st.pivot(index='Group',columns='mode',values=['N_assessed','N_flagged','PCE_mean','Physical_flag_rate_pct']).reset_index().pipe(lambda x:x.set_axis(['_'.join(str(i) for i in k if i) for k in x.columns],axis=1)),'Run36_Sensitivity_Analysis')
    overlap=pd.crosstab(p[p.Group.isin(GROUPS)].Run_ID,p[p.Group.isin(GROUPS)].Group).reindex(columns=GROUPS);save((overlap.T@overlap).rename_axis('Group').reset_index(),'Run36_Strategy_Overlap')
    save(d[d.Primary & d.numerical_curve_pass].sort_values('eta',ascending=False)[['Run_ID','Candidate_ID','Group_membership','Abs_Material_ID','ETL_Material_ID','HTL_Material_ID','Abs_Eg_eV','Voc','Jsc','FF','eta','SQ_reference_pct']+[x+'_PCE_Pred_Mean' for x in MODELS]],'Run36_Strict_Primary_Ranking38')
    print(st.to_string(index=False)); print(met.to_string(index=False))
if __name__=='__main__': main()
