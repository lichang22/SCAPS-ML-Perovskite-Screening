import csv,sys,zipfile,io
from pathlib import Path
root=Path(sys.argv[1]); out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
def read(f):return list(csv.DictReader(f))
m=read((root/'Run43_Anomaly_Manifest37.csv').open());a=read((root/'Run43_JV_Evidence_Audit74.csv').open());z=zipfile.ZipFile(root/'Run43_Integrated_Final.zip');assert z.testzip() is None
s={r['device']:r for r in read(io.StringIO(z.read('Server_Results/10_Representative_Diagnosis.csv').decode()))}; j={(r['Master_Row_ID'],r['Mode']):r for r in a};assert len(m)==37 and len(j)==74 and len({r['Master_Row_ID'] for r in m})==37
rows=[]
for r in m:
 i=r['Master_Row_ID']; p=j[i,'P0'];t=j[i,'P1'];assert all(x['Audit_J0_bracketed']=='True' for x in (p,t));assert all(r[x+'_Voc_ge_Eg']=='True' for x in ('P0','P1'))
 rep={'K3OCl':'M02033','K3OI':'M02140','Ba3PCl3':'M03785'}[r['Abs_Material_ID']]; direct=i in s
 rows.append(dict(Master_Row_ID=i,Absorber=r['Abs_Material_ID'],ETL=r['ETL_Material_ID'],HTL=r['HTL_Material_ID'],Eg_eV=r['Abs_Eg_eV'],P0_Voc_V=r['P0_Voc'],P1_Voc_V=r['P1_Voc'],P0_excess_V=r['P0_Voc_minus_Eg_over_q_V'],P1_excess_V=r['P1_Voc_minus_Eg_over_q_V'],P0_crossing_audit=p['Audit_J0_bracketed'],P1_crossing_audit=t['Audit_J0_bracketed'],P0_raw_crossing=p['Raw_final_J0_bracketed'],P1_raw_crossing=t['Raw_final_J0_bracketed'],Representative_ID=rep,Optical_evidence='Direct suppression test (P1)' if direct else 'Same material stack only; untested',ETL_suppression_Jsc_drop_pct=s[i]['ETL_suppression_drop_pct'] if direct else '',Mechanism_status='ETL-dependent photocurrent supported; origin of excess Voc unresolved' if direct else 'Unresolved; optical hypothesis from representative stack',Contact_mechanism='Not established',Final_extrapolation='Not supported by available crossing audit',Exclude_all_matched_modes=True))
def write(name,rows):
 with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
write('Table_S42_Provisional.csv',rows);write('Run44_Exclusion37.csv',[{'Master_Row_ID':r['Master_Row_ID']} for r in rows]);print('Rows',len(rows),'Direct optical tests',len(s),'Raw P0/P1 crossings',sum(r['Raw_final_J0_bracketed']=='True' for r in a))
