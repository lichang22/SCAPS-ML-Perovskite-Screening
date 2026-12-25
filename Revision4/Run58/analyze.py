from pathlib import Path
import argparse,zipfile,re,hashlib
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--data',default='/mnt/data');p.add_argument('--out',default='results');a=p.parse_args();root=Path(a.data);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
def readzip(z,s):
 with zipfile.ZipFile(root/z) as f:return pd.read_csv(f.open(next(n for n in f.namelist() if n.endswith(s))))
r=readzip('Revision4_Integrated_Inputs.zip','Run54_Matched_Random20.csv'); ml=readzip('Revision4_Integrated_Inputs.zip','Run54_Historical_ML25.csv');src=pd.read_csv(root/'Run55_P0_Source_Index.csv');assert len(r)==20 and len(ml)==25 and not set(r.Candidate_ID)&set(ml.Candidate_ID)
archives={'P1':['R55.zip','R55-2.zip','R55-3.zip','R55-4.zip'],'P2H':['55-5.zip','R56-V16.zip','R56-2.zip']}; rows=[]; final=[]
num=r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
def val(t,k,eq=True):
 m=re.search(r'^\s*'+re.escape(k)+(r'\s*=\s*' if eq else r'\s+')+'('+num+')',t,re.M);return float(m[1]) if m else np.nan
for mode,zz in archives.items():
 for order,z in enumerate(zz):
  with zipfile.ZipFile(root/z) as f:
   names={Path(n).name:n for n in f.namelist() if not n.endswith('/')}
   for name,n in names.items():
    if not name.endswith('.iv'):continue
    i=int(re.search(r'R\d+_(\d+)',name)[1]); t=f.read(n).decode('latin1'); tn=names.get(name[:-3]+'.txt'); txt=f.read(tn).decode('latin1') if tn else ''; vj=np.array([[float(x) for x in l.split()[:2]] for l in t.splitlines() if re.match(r'^\s*'+num+r'\s+'+num+r'\s+',l) and len(l.split())==11]); d=dict(mode=mode,i=i,archive=z,file=name,order=order,points=len(vj),sha256=hashlib.sha256(f.read(n)).hexdigest()); vals=np.array([val(t,k) for k in ['Voc','Jsc','FF','eta']]); tv=np.array([val(txt,k,False) for k in ['xvalue','yvalue','zvalue','uvalue']]);voc,jsc,ff,eta=vals;vm,jm=val(t,'V_MPP'),val(t,'J_MPP');d.update(zip(['Voc','Jsc','FF','PCE'],vals));d['identity_error']=abs(eta-voc*jsc*ff/100);d['MPP_error']=abs(eta-vm*abs(jm));d['export_agreement']=bool(np.all(abs(vals-tv)<=np.array([2e-6,6e-6,6e-5,6e-5])));d['extrapolated']='extrapolated' in t.lower();d['bracket']=False;d['grid_ok']=False;d['MPP_inside']=False;d['Jsc_error']=np.nan
    if len(vj)>2:
     v,j=vj.T;d.update(Vmax=v[-1],Jend=j[-1],grid_ok=bool(v[0]==0 and np.isfinite(vj).all() and (np.diff(v)>0).all()),bracket=bool(((j[:-1]<=0)&(j[1:]>=0)).any()),MPP_inside=bool(v[0]<vm<v[-1] and 0<np.argmax(-v*j)<len(v)-1),Jsc_error=abs(jsc+j[0]))
    d['conditions_ok']=bool('Calculation under illumination' in t and 'AM1_5G 1 sun.spe' in t and val(t,'Temperature',False)==300 and val(t,'Incident power on solar cell structure',False)==100 and name.split('_V')[0]+'.def' in t)
    d['numerical_pass']=bool(d['conditions_ok'] and d['grid_ok'] and d['bracket'] and d['MPP_inside'] and not d['extrapolated'] and d['export_agreement'] and voc>0 and jsc>0 and 0<ff<=100 and eta>0 and d['identity_error']<=.001 and d['MPP_error']<=.001 and d['Jsc_error']<=1e-5);rows.append(d)
 for i in range(1,21):
  rr=r.iloc[i-1]; candidates=[d for d in rows if d['mode']==mode and d['i']==i]; good=[d for d in candidates if d['numerical_pass']]; d=max(good or candidates,key=lambda x:x['order']).copy() if candidates else dict(mode=mode,i=i,numerical_pass=False); sq=src.loc[np.isclose(src.Abs_Eg_eV,rr.Abs_Eg_eV,atol=1e-9,rtol=0),'Original_SQ_reference_pct'].dropna().unique(); assert len(sq)>0 and np.ptp(sq)<1e-8,(i,sq);d.update(Candidate_ID=rr.Candidate_ID,Abs_Material_ID=rr.Abs_Material_ID,Eg=rr.Abs_Eg_eV,SQ=sq[0]);d['physical_pass']=bool(d['numerical_pass'] and d['Voc']<d['Eg'] and d['PCE']<=d['SQ']);d['accepted_PCE']=d.get('PCE') if d['physical_pass'] else np.nan;final.append(d)
pd.DataFrame(rows).to_csv(out/'Run57_Attempts.csv',index=False);f=pd.DataFrame(final);f.to_csv(out/'Run57_Device_audit40.csv',index=False);print(f[['mode','i','numerical_pass','physical_pass','accepted_PCE']].to_string(index=False));rng=np.random.default_rng(42);stats=[];contr=[]
for mode in archives:
 x=ml[['Abs_Material_ID',mode+'_PCE']].rename(columns={mode+'_PCE':'p'}); y=f[f['mode']==mode][['Abs_Material_ID','accepted_PCE','SQ']].rename(columns={'accepted_PCE':'p'}); yy=y.dropna(subset=['p']);u=x.p.to_numpy();v=yy.p.to_numpy();
 for label,w,n in [('ML25',u,25),('Random20',v,20)]:stats.append(dict(mode=mode,group=label,n=len(w),total=n,mean=w.mean(),median=np.median(w),sd=w.std(ddof=1),q1=np.quantile(w,.25),q3=np.quantile(w,.75)))
 b=u[rng.integers(len(u),size=(10000,len(u)))].mean(1)-v[rng.integers(len(v),size=(10000,len(v)))].mean(1)
 def cluster(t):
  g=t.groupby('Abs_Material_ID').p.agg(['sum','count']).to_numpy();ix=rng.integers(len(g),size=(10000,len(g)));s=g[ix].sum(1);return s[:,0]/s[:,1]
 c=cluster(x)-cluster(yy);missing=y.p.isna();contr.append(dict(mode=mode,difference=u.mean()-v.mean(),CI_low=np.quantile(b,.025),CI_high=np.quantile(b,.975),cluster_low=np.quantile(c,.025),cluster_high=np.quantile(c,.975),missing_n=missing.sum(),difference_if_missing_zero=u.mean()-v.sum()/20,difference_if_missing_SQ=u.mean()-(v.sum()+y.loc[missing,'SQ'].sum())/20))
pd.DataFrame(stats).to_csv(out/'Run58_Statistics.csv',index=False);pd.DataFrame(contr).to_csv(out/'Run58_Contrasts.csv',index=False);print(pd.DataFrame(stats));print(pd.DataFrame(contr).to_string(index=False))
