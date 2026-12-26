from pathlib import Path
import zipfile,re,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
out=root/'results';out.mkdir(exist_ok=True)
# Fixed teacher-provided order, band gaps and SQ references, transcribed from terminal listing.
ids='06542 06548 07934 07931 09043 09098 00099 02937 03664 03674 07841 07831 05293 05290 05407 05408 04643 06618 06622 06398'.split()
mat='CsSnI3 CsSnI3 CsSnBr3 CsSnBr3 RbPbI3 RbPbI3 K3BrO K3BrO Ba3NCl3 Ba3NCl3 KGeI3 KGeI3 Sr3AsI3 Sr3AsI3 Sr3BiI3 Sr3BiI3 Sr3SbI3 RbGeCl3 RbGeCl3 Mg3AsBr3'.split()
eg=[1.3,1.3,1.27,1.27,1.38,1.38,1.343,1.343,1.2,1.2,1.45,1.45,1.265,1.265,1.164,1.164,1.307,.92,.92,1.269]
sq=[32.57,32.57,32.621,32.621,32.842,32.842,32.7162,32.7162,32.74,32.74,32.275,32.275,32.6295,32.6295,32.5564,32.5564,32.5938,29.076,29.076,32.6227]
p1=[23.2148,22.9,29.6978,29.4672,31.3262,31.3271,32.0454,32.2201,31.5492,31.5492,30.8816,30.8533,31.3285,31.3229,31.5301,31.4687,31.776,28.618,28.6156,27.5234]
num=r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
def val(t,k,eq=True):
 m=re.search(r'^\s*'+re.escape(k)+(r'\s*=\s*' if eq else r'\s+')+'('+num+')',t,re.M);return float(m[1]) if m else np.nan
rows=[]
with zipfile.ZipFile(root/'Run64_DB20_P2H_Raw_Results.zip') as z:
 assert z.testzip() is None
 names={Path(n).name:n for n in z.namelist() if not n.endswith('/')};assert len(names)==40
 for i,(mid,m,e,s,p) in enumerate(zip(ids,mat,eg,sq,p1),1):
  name=f'R64_{i:03d}_M{mid}_P2H_V14';raw=z.read(names[name+'.iv']);t=raw.decode('latin1');txt=z.read(names[name+'.txt']).decode('latin1');vj=np.array([[float(x) for x in l.split()[:2]] for l in t.splitlines() if re.match(r'^\s*'+num+r'\s+'+num+r'\s+',l) and len(l.split())==11]);vals=np.array([val(t,k) for k in ['Voc','Jsc','FF','eta']]);tv=np.array([val(txt,k,False) for k in ['xvalue','yvalue','zvalue','uvalue']]);voc,jsc,ff,eta=vals;vm,jm=val(t,'V_MPP'),val(t,'J_MPP');v,j=vj.T
  d=dict(Rank=i,Master_Row_ID='M'+mid,Abs_Material_ID=m,Eg=e,SQ=s,P1_PCE=p,Voc=voc,Jsc=jsc,FF=ff,PCE=eta,points=len(v),Vmax=v[-1],Jend=j[-1],identity_error=abs(eta-voc*jsc*ff/100),MPP_error=abs(eta-vm*abs(jm)),Jsc_error=abs(jsc+j[0]),export_agreement=bool(np.all(abs(vals-tv)<=np.array([2e-6,6e-6,6e-5,6e-5]))),extrapolated='extrapolated' in t.lower(),grid_ok=bool(v[0]==0 and np.isfinite(vj).all() and (np.diff(v)>0).all()),bracket=bool(((j[:-1]<=0)&(j[1:]>=0)).any()),MPP_inside=bool(v[0]<vm<v[-1] and 0<np.argmax(-v*j)<len(v)-1),conditions_ok=bool('Calculation under illumination' in t and 'AM1_5G 1 sun.spe' in t and val(t,'Temperature',False)==300 and val(t,'Incident power on solar cell structure',False)==100 and name.split('_V')[0]+'.def' in t),sha256=hashlib.sha256(raw).hexdigest())
  d['numerical_pass']=bool(d['conditions_ok'] and d['grid_ok'] and d['bracket'] and d['MPP_inside'] and not d['extrapolated'] and d['export_agreement'] and voc>0 and jsc>0 and 0<ff<=100 and eta>0 and d['identity_error']<=.001 and d['MPP_error']<=.001 and d['Jsc_error']<=1e-5);d['physical_pass']=bool(d['numerical_pass'] and voc<e and eta<=s);d['accepted_PCE']=eta if d['physical_pass'] else np.nan;rows.append(d)
f=pd.DataFrame(rows);f.to_csv(out/'Device_audit.csv',index=False)
ml=pd.read_csv(root/'Historical_ML25.csv');ra=pd.read_csv(root/'Historical_Random_audit.csv');assert len(ml)==25 and ml.Candidate_ID.nunique()==25 and ml.P2H_status.eq('Result_audit_pass').all() and not ml.physical_flag.any();assert abs(ml.P2H_PCE.mean()-20.99342)<1e-8
x=ml[['Abs_Material_ID','P2H_PCE']].rename(columns={'P2H_PCE':'p'});y=f[['Abs_Material_ID','accepted_PCE']].dropna().rename(columns={'accepted_PCE':'p'});r=ra.loc[(ra['mode']=='P2H') & ra.physical_pass,'accepted_PCE'].to_numpy();u=x.p.to_numpy();v=y.p.to_numpy();rng=np.random.default_rng(42);b=u[rng.integers(len(u),size=(10000,len(u)))].mean(1)-v[rng.integers(len(v),size=(10000,len(v)))].mean(1)
def cluster(t):
 g=t.groupby('Abs_Material_ID').p.agg(['sum','count']).to_numpy();s=g[rng.integers(len(g),size=(10000,len(g)))].sum(1);return s[:,0]/s[:,1]
c=cluster(x)-cluster(y);pd.DataFrame({'device_difference':b,'absorber_cluster_difference':c}).to_csv(out/'Bootstrap_10000.csv',index=False)
st=pd.DataFrame([dict(group=k,n=len(w),total=n,mean=w.mean(),median=np.median(w),sd=w.std(ddof=1)) for k,w,n in [('ML25',u,25),('Database Top20',v,20),('Matched Random20',r,20)]]);st.to_csv(out/'Group_statistics.csv',index=False);co=pd.DataFrame([dict(difference=u.mean()-v.mean(),CI_low=np.quantile(b,.025),CI_high=np.quantile(b,.975),cluster_low=np.quantile(c,.025),cluster_high=np.quantile(c,.975))]);co.to_csv(out/'Contrast.csv',index=False);print(f[['Master_Row_ID','PCE','numerical_pass','physical_pass']].to_string(index=False));print(st);print(co)
plt.rcParams.update({'font.family':'Liberation Serif','font.size':12});fig,ax=plt.subplots(figsize=(6.6,4.2));colors=['#4C78A8','#D6A052','#B7A7C7'];bp=ax.boxplot([u,v,r],patch_artist=True,showfliers=False,widths=.48);rr=np.random.default_rng(42)
for i,(w,col,box) in enumerate(zip([u,v,r],colors,bp['boxes']),1):
 box.set(facecolor=col,alpha=.25);ax.scatter(i+rr.uniform(-.12,.12,len(w)),w,color=col,s=24,edgecolor='black',linewidth=.35,zorder=3);ax.scatter(i,w.mean(),marker='D',facecolor='white',edgecolor='black',zorder=4);ax.text(i,34,f'{len(w)}/{[25,20,20][i-1]} valid',ha='center',fontsize=10)
ax.set_xticks([1,2,3],['ML25','Database Top20','Matched Random20']);ax.set_ylabel('P2-H PCE (%)');ax.set_ylim(0,36);ax.grid(axis='y',alpha=.2);fig.tight_layout()
for ext in ['pdf','svg','png']:fig.savefig(out/f'Group_comparison.{ext}',dpi=1200 if ext=='png' else 300)
