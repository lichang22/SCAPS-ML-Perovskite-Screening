import argparse, zipfile, tempfile, importlib.util
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--prepared',required=True);p.add_argument('--results',required=True);p.add_argument('--out',required=True);a=p.parse_args()
with tempfile.TemporaryDirectory() as t:
 root=Path(t)
 with zipfile.ZipFile(a.prepared) as z:
  m=pd.read_csv(z.open('Run49_P2H/Manifest.csv')); (root/'parser.py').write_bytes(z.read('Run49_P2H/scaps_iv_parser.py'))
 spec=importlib.util.spec_from_file_location('parser',root/'parser.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 assert len(m)==m.Candidate_ID.nunique()==40
 rows=[]
 with zipfile.ZipFile(a.results) as z:
  for _,r in m.iterrows():
   d={k:r[k] for k in ['stem','Candidate_ID','cohort','Abs_Material_ID','Abs_Eg_eV','SQ_reference_pct']};d['P1_PCE']=r['eta']
   try:
    for ext in ['iv','txt']:
     name=r.stem+'.'+ext; matches=[n for n in z.namelist() if Path(n).name==name];assert len(matches)==1,name;(root/name).write_bytes(z.read(matches[0]))
    d.update(mod.audit(root/(r.stem+'.iv'),root/(r.stem+'.txt')))
    d['SQ_ratio']=d['SCAPS_PCE']/float(r.SQ_reference_pct);d['Voc_minus_Eg']=d['SCAPS_Voc']-float(r.Abs_Eg_eV);d['physical_flag']=d['Voc_minus_Eg']>=0 or d['SQ_ratio']>1
   except Exception as e: d.update(SCAPS_Status='Review_required',Notes=str(e))
   rows.append(d)
 df=pd.DataFrame(rows);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);df.to_csv(out/'Run50_Preliminary_Audit40.csv',index=False)
 print(df.groupby(['cohort','SCAPS_Status']).size());print(df[['stem','SCAPS_Status','Notes']].to_string(index=False));print(df.groupby('cohort')[['SCAPS_PCE','SQ_ratio']].agg(['min','max','mean','median']));print(df.physical_flag.value_counts(dropna=False))
