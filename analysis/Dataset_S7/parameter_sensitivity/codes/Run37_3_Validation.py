from pathlib import Path
import zipfile, re, hashlib, numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]; RAW=ROOT/'raw'; OUT=ROOT/'data'
OUT.mkdir(exist_ok=True)
num=r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
order=['R37_Pilot_004_ZnO3','R37_Pilot_004_ZnO2','R37_004_PTAA1','R37_006_Base','R37_006_TiO2_1','R37_006_Cu2O_1','R37_006_Cu2O_3','R37_006_Cu2O_5','R37_Mg3SbCl3_Base2','R37_Mg3SbCl3_Abs1']
labels=['ZnO-3 (base)','ZnO-2','PTAA-1','Cu2O-4 / TiO2-2 (base)','TiO2-1','Cu2O-1','Cu2O-3','Cu2O-5','Mg3SbCl3-2 (base)','Mg3SbCl3-1']
base=[order[0]]*3+[order[3]]*5+[order[8]]*2
roles=['Baseline','ETL','HTL','Baseline','ETL','HTL','HTL','HTL','Baseline','Abs']
mat=['K3BrO']*3+['Ba3NCl3']*5+['Mg3SbCl3']*2
m=pd.concat([pd.read_csv(RAW/'pilot_manifest.csv'),pd.read_csv(RAW/'formal_manifest.csv')],ignore_index=True).set_index('Run_ID')
sq=pd.read_csv(RAW/'SQ_reference.csv'); audit=pd.read_csv(RAW/'Dataset_S2_provenance_AUDIT_DRAFT.csv')
rows=[]; curves=[]
for arc,tag in [('37.zip','V12'),('37补.zip','V12'),('37补2.zip','V14')]:
 with zipfile.ZipFile(RAW/arc) as z:
  assert z.testzip() is None
  for n in z.namelist():
   if not n.endswith('.iv'):continue
   s=z.read(n).decode('latin1'); t=z.read(n[:-3]+'.txt').decode('latin1'); rid=Path(n).stem.removesuffix('_Recovery_V14').removesuffix('_V12'); assert rid in order
   assert re.search(r'problem definition file\s*:\s*[^\n]*'+re.escape(rid)+r'\.def',s)
   a=np.array([[float(x) for x in l.split()] for l in s.splitlines() if re.fullmatch(r'\s*'+num+r'(?:\s+'+num+r'){10}\s*',l)])
   assert a.shape[1]==11 and a[0,0]==0 and np.allclose(np.diff(a[:,0]),.02)
   v,j,rec,gen=a[:,:4].T
   vals={k:float(re.search(r'^'+k+r'\s*=\s*('+num+r')',s,re.M)[1]) for k in ['Voc','Jsc','FF','eta','V_MPP','J_MPP']}
   xt=[float(re.search(r'^'+k+r'\s+('+num+r')',t,re.M)[1]) for k in ['xvalue','yvalue','zvalue','uvalue']]
   cross=bool(np.any(j[:-1]*j[1:]<=0)); extra=bool(re.search('extrapolated',s,re.I))
   # Absorber is the second layer in the supplied four-layer DEFs.
   b=(RAW/'def'/f'{rid}.def').read_bytes(); sha=hashlib.sha256(b).hexdigest(); assert sha==m.loc[rid,'DEF_SHA256']
   layers=re.split(r'^layer\s*$',b.decode('latin1'),flags=re.M); eg=float(re.search(r'^Eg\s*:\s*('+num+r')',layers[2],re.M)[1]); assert sq.Eg_eV.min()<=eg<=sq.Eg_eV.max()
   limit=np.interp(eg,sq.Eg_eV,sq.SQ_PCE_pct)
   err=abs(vals['eta']-vals['Voc']*vals['Jsc']*vals['FF']/100); mpp=abs(vals['eta']-vals['V_MPP']*vals['J_MPP']); jerr=abs(vals['Jsc']+j[0]); txerr=max(abs(np.array(xt)-np.array([vals[k] for k in ['Voc','Jsc','FF','eta']])))
   passed=cross and not extra and err<1e-4 and mpp<1e-4 and jerr<1e-6 and txerr<1e-4
   rows.append(dict(Run_ID=rid,Source=arc,Scan=tag,DEF_SHA256=sha,Abs_Eg_eV=eg,SQ_reference_pct=limit,**vals,N_IV=len(v),Vmax=v[-1],J_at_Vmax=j[-1],zero_crossing=cross,extrapolated=extra,PCE_error=err,MPP_error=mpp,Jsc_error=jerr,IV_TXT_max_abs_error=txerr,max_current_balance_abs=max(abs(j-rec+gen)),numerical_pass=passed,SQ_flag_strict=vals['eta']>limit if passed else None,Voc_flag_strict=vals['Voc']>=eg if passed else None))
   curves.extend(dict(Run_ID=rid,Scan=tag,V=vv,J=jj,Power_mW_cm2=-vv*jj) for vv,jj in zip(v,j))
allr=pd.DataFrame(rows); assert len(allr)==12
final=allr.sort_values('Scan').drop_duplicates('Run_ID',keep='last').set_index('Run_ID').loc[order].reset_index(); assert final.numerical_pass.all()
final['Baseline_ID']=base;final['Label']=labels;final['Role']=roles;final['Absorber']=mat
for k in ['Voc','Jsc','FF','eta']:
 baseline=final.set_index('Run_ID')[k].loc[base].to_numpy(); final['Delta_'+k]=final[k]-baseline;final['Relative_'+k+'_pct']=100*(final[k]-baseline)/baseline
final['SQ_margin_pp']=final.SQ_reference_pct-final.eta
pairs=final[final.Role!='Baseline'].copy(); prov=pd.crosstab(audit.Layer,audit.Literature_verification_status).reindex(['Abs','ETL','HTL']);
for name,d in [('Run37_Final_Results10',final),('Run37_Paired_Sensitivity7',pairs),('Run37_All_Attempts12',allr),('Run37_Recovery_Comparison4',allr[allr.Run_ID.str.contains('Mg3SbCl3')]),('Run37_IV_Curves',pd.DataFrame(curves)),('Run37_Provenance_Coverage',prov.reset_index())]:d.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
print(final[['Run_ID','Abs_Eg_eV','SQ_reference_pct','Voc','Jsc','FF','eta','N_IV','numerical_pass','SQ_flag_strict','Voc_flag_strict','Delta_eta']].to_string(index=False));print(final[['PCE_error','MPP_error','Jsc_error','IV_TXT_max_abs_error','max_current_balance_abs']].max());print(prov)
