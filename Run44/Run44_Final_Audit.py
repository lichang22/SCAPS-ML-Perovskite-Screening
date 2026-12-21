import zipfile,pandas as pd,numpy as np,json,hashlib
from scipy.stats import spearmanr
from pathlib import Path
import sys
z=zipfile.ZipFile(sys.argv[1]); q=zipfile.ZipFile(sys.argv[2]); out=Path(sys.argv[3]);out.mkdir(exist_ok=True)
def read(n,zz=z):return pd.read_csv(zz.open(n))
def r(k,n):return read(('Run33_reference/Run33_' if k==33 else 'Run44_outputs/Run44_')+n+'.csv')
key=['Subset','Protocol','Dataset','Target']; id='Master_Row_ID'; exc=set(read('Run44_Exclusion37.csv')[id]); f=r(44,'Fold_Map'); old=r(33,'Fold_Map'); ids=set(f[id]);assert len(exc)==37 and ids==set(old[id])-exc
for n in ['Fold_Map','Pair_Manifest']:
 pd.testing.assert_frame_equal(r(33,n).query('Master_Row_ID in @ids').sort_values(id).reset_index(drop=True),r(44,n).sort_values(id).reset_index(drop=True))
for d in ['Original','P0','P1']:
 a=read('data_original/'+d+'_Matched_1442.csv',q);b=read('data/'+d+'_Matched_1405.csv');pd.testing.assert_frame_equal(a.query('Master_Row_ID in @ids').sort_values(id).reset_index(drop=True),b.sort_values(id).reset_index(drop=True),check_exact=False,rtol=1e-12,atol=1e-12)
for k in [33,44]:
 o=r(k,'OOF');s=r(k,'Summary');m=r(k,'Pair_Manifest');fm=r(k,'Fold_Map').set_index(id); rows=[]
 assert not o.duplicated(key+[id]).any()
 for g,t in o.groupby(key):
  sub,mode,d,target=g;y=t.Observed.to_numpy();p=t.Predicted.to_numpy();e=p-y
  expected=set(m[id] if sub=='Matched' else m.loc[m['Both_physical_pass' if sub=='BothPhysical' else 'Strict_pass'],id]);assert set(t[id])==expected
  assert np.array_equal(t.Fold.to_numpy(),fm.loc[t[id],mode+'_fold'].to_numpy())
  rows.append(dict(zip(key,g),N=len(t),R2=1-(e@e)/((y-y.mean())@(y-y.mean())),RMSE=np.sqrt(np.mean(e**2)),MAE=np.mean(abs(e)),Spearman=spearmanr(y,p).statistic))
 a=pd.DataFrame(rows).merge(s,on=key,suffixes=('_recalc','_reported'));assert len(a)==54
 for c in ['N','R2','RMSE','MAE','Spearman']:a[c+'_absdiff']=abs(a[c+'_recalc']-a[c+'_reported']);assert a[c+'_absdiff'].max()<1e-10
 a.to_csv(out/f'Run{k}_OOF_Audit.csv',index=False);print(k,a.filter(like='absdiff').max().to_dict())
for mode,cols in [('absorber',['Abs_Material_ID']),('transport_pair',['ETL_Material_ID','HTL_Material_ID'])]:assert f.groupby(cols)[mode+'_fold'].nunique().max()==1
s=r(44,'Summary');c=r(33,'Summary').merge(s,on=key,suffixes=('_33','_44'))
for metric in ['R2','RMSE','MAE','Spearman']:c['delta_'+metric]=c[metric+'_44']-c[metric+'_33']
c.to_csv(out/'Run33_Run44_Comparison.csv',index=False);s.to_csv(out/'Table_S32_Data.csv',index=False);s.query("Subset=='Matched' and Protocol=='absorber'").to_csv(out/'Table6_Absorber_Candidate.csv',index=False)
a=r(33,'OOF').merge(r(44,'OOF'),on=key+[id],suffixes=('_33','_44'));a['abs_pred_diff']=abs(a.Predicted_33-a.Predicted_44);print(a.groupby('Subset').abs_pred_diff.agg(['size','max','mean']));print(c.groupby('Subset')[[x for x in c if x.startswith('delta_')]].agg(lambda x:abs(x).max()));print(c.query("Subset=='Matched' and Protocol=='absorber'")[[*key,'RMSE_33','RMSE_44','R2_33','R2_44']].to_string(index=False));print('metadata',json.loads(z.read('Run44_outputs/Run44_Metadata.json'))['elapsed_seconds'])
