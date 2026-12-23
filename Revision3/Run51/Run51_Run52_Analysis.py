import argparse
from pathlib import Path
import numpy as np
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--out',default='results');a=p.parse_args(); root=Path(a.data); out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
def read(n): return pd.read_csv(root/(n+'.csv'))
def save(d,n): d.to_csv(out/(n+'.csv'),index=False)
d=read('Device_results40'); h=read('Run50_Preliminary_Audit40'); s=read('Strategy_memberships'); key='Candidate_ID'
assert len(d)==len(h)==d[key].nunique()==h[key].nunique()==40 and set(d[key])==set(h[key]); assert d.set_index(key).cohort.sort_index().equals(h.set_index(key).cohort.sort_index())
assert h.SCAPS_Status.eq('Result_audit_pass').all() and (~h.physical_flag).all()
h['MPP_error_pp']=(h.SCAPS_PCE-100*h.V_MPP*h.J_MPP.abs()/h.Incident_power_mW_cm2).abs();h['Jsc_error_abs']=(h.SCAPS_Jsc-h.Jsc_from_grid).abs();h['PCE_error_abs']=h.PCE_identity_residual_pp.abs()
for k,t in [('Voc',2e-6),('Jsc',6e-6),('FF',6e-5),('PCE',6e-5)]: assert (h['SCAPS_'+k].sub(h['TXT_'+k]).abs()<=t).all()
assert (h.MPP_error_pp<=1e-3).all() and (h.Jsc_error_abs<=1e-5).all() and (h.PCE_error_abs<=1e-3).all() and h.SCAPS_FF.gt(0).all()
h['tighter_residual_pass']=(h.MPP_error_pp<=1e-4)&(h.PCE_error_abs<=1e-4)&(h.Jsc_error_abs<=1e-6);save(h,'Run50_Tolerance_Review40')
x=d[[key,'cohort','Run_ID','Abs_Material_ID','ETL_Material_ID','HTL_Material_ID','SQ_reference_pct','eta','Voc','Jsc','FF','SCAPS_Status']+[m+'_PCE_Pred_Mean' for m in ['R24','Original','P0','P1']]+['SCAPS_'+k for k in ['Voc','Jsc','FF','PCE']]].copy();x=x.rename(columns={'eta':'P1_PCE','Voc':'P1_Voc','Jsc':'P1_Jsc','FF':'P1_FF','SCAPS_Status':'P2L_status',**{'SCAPS_'+k:'P2L_'+k for k in ['Voc','Jsc','FF','PCE']}})
x=x.merge(h[[key,'P1_PCE','SQ_reference_pct','SCAPS_Status','physical_flag']+['SCAPS_'+k for k in ['Voc','Jsc','FF','PCE']]].rename(columns={'P1_PCE':'P1_check','SQ_reference_pct':'SQ_check','SCAPS_Status':'P2H_status',**{'SCAPS_'+k:'P2H_'+k for k in ['Voc','Jsc','FF','PCE']}}),on=key,validate='one_to_one');assert np.allclose(x.SQ_reference_pct,x.SQ_check); f=x.cohort.eq('formal');assert np.allclose(x.loc[f,'P1_PCE'],x.loc[f,'P1_check']); labels=['P1','P2L','P2H'];
for l in labels: x[l+'_SQ_pct']=100*x[l+'_PCE']/x.SQ_reference_pct
save(x,'Run51_Device_results40'); z=x[f].copy();assert len(z)==38; cols=[l+'_PCE' for l in labels];save(z[cols].corr(method='spearman').reset_index(),'Run51_Rank_correlations');save(z[cols+[l+'_SQ_pct' for l in labels]].agg(['min','max','mean','median']).reset_index(),'Run51_Summary');
y=s[['Group',key]].merge(z,on=key,validate='many_to_one');assert len(y)==46 and not y.duplicated(['Group',key]).any();save(y,'Run51_Strategy_memberships'); rows=[]
for g,v in y.groupby('Group'):
 for l in labels:
  q=v[l+'_PCE'];rows.append(dict(Group=g,Label=l,n=len(q),mean=q.mean(),median=q.median(),min=q.min(),max=q.max()))
save(pd.DataFrame(rows),'Run51_Strategy_statistics'); ml=set(y.loc[y.Group.isin(['R24','Original','P0','P1']),key]); ctrl=set(y.loc[y.Group.isin(['Random','Rule']),key]);assert len(ml)==25 and len(ctrl)==13 and not ml&ctrl and ml|ctrl==set(z[key]); rng=np.random.default_rng(42); i=rng.integers(25,size=(2000,25));j=rng.integers(13,size=(2000,13));rows=[]
for l in labels:
 u=z.loc[z[key].isin(ml),l+'_PCE'].to_numpy();v=z.loc[z[key].isin(ctrl),l+'_PCE'].to_numpy(); b=u[i].mean(1)-v[j].mean(1);lo,hi=np.quantile(b,[.025,.975]);rows.append(dict(Label=l,n_ML=25,n_control=13,ML_mean=u.mean(),control_mean=v.mean(),difference=u.mean()-v.mean(),CI_low=lo,CI_high=hi))
save(pd.DataFrame(rows),'Run51_Group_bootstrap');print(pd.DataFrame(rows).to_string(index=False));rows=[]; contrasts=[]; idx=np.random.default_rng(42).integers(38,size=(2000,38))
for l in labels:
 errors={}
 for m in ['R24','Original','P0','P1']:
  pred=z[m+'_PCE_Pred_Mean']; actual=z[l+'_PCE'];e=(pred-actual).to_numpy();errors[m]=e;rows.append(dict(Model=m,Label=l,n=38,MAE=np.abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),MBE=e.mean(),Spearman=pred.corr(actual,method='spearman')))
 for metric,fn in [('RMSE',lambda e:np.sqrt(np.mean(e**2,axis=-1))),('MBE',lambda e:np.mean(e,axis=-1))]:
  u,v=errors['P1'],errors['Original']; b=fn(u[idx])-fn(v[idx]);lo,hi=np.quantile(b,[.025,.975]);contrasts.append(dict(Label=l,Metric=metric,Estimate=fn(u)-fn(v),CI_low=lo,CI_high=hi))
save(pd.DataFrame(rows),'Run52_Model_metrics');save(pd.DataFrame(contrasts),'Run52_Paired_bootstrap');print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(contrasts).to_string(index=False));print('Tighter residual checks:',h.tighter_residual_pass.sum(),'/40')
