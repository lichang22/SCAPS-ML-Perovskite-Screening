import argparse,csv,io,re,zipfile,hashlib,statistics
from pathlib import Path

def member(z,s):
 n=[n for n in z.namelist() if n.endswith('/'+s)]; assert len(n)==1,(s,n); return z.read(n[0])
def rows(z,s): return list(csv.DictReader(io.StringIO(member(z,s).decode('utf-8-sig'))))
def write(p,r):
 with p.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in r for k in x))); w.writeheader(); w.writerows(r)
def fields(s,k): return re.findall(r'^'+re.escape(k)+r'\s*:\s*([^\r\n]+)',s,re.M)
def val(s,k): return float(fields(s,k)[0].split()[0])
def sections(s):
 a=re.split(r'(?m)(?=^layer\r?$|^interface properties\r?$|^front contact\r?$)',s); assert len(a)==9,len(a); return a

def change(s,k,floor,indices=(0,)):
 pat=r'(?m)^('+re.escape(k)+r'\s*:[ \t]*)([^\r\n]+)'; m=list(re.finditer(pat,s)); assert len(m)==1,(k,len(m)); m=m[0]; body=m[2]; nums=list(re.finditer(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?',body.split('[')[0]));
 for i in reversed(indices):
  n=nums[i]; v=float(n[0]);
  if v<floor: body=body[:n.start()]+format(floor,'.6e')+body[n.end():]
 return s[:m.start(2)]+body+s[m.end(2):]
def main():
 p=argparse.ArgumentParser(); p.add_argument('--p1',default='Run36_SCAPS_P1.zip'); p.add_argument('--supp',default='Supplementary_Datasets_S1-S7.zip'); p.add_argument('--out',default='Run45'); p.add_argument('--results'); a=p.parse_args(); o=Path(a.out); o.mkdir(exist_ok=True); (o/'def').mkdir(exist_ok=True); (o/'script').mkdir(exist_ok=True)
 with zipfile.ZipFile(a.p1) as z,zipfile.ZipFile(a.supp) as q:
  manifest=rows(z,'Run36_Simulation_manifest.csv'); rank=rows(q,'Run36_Strict_Primary_Ranking38.csv'); lookup={r['Run_ID']:r for r in manifest}; audit=[]; defs={}
  for r in manifest:
   raw=member(z,r['DEF_File']); assert hashlib.sha256(raw).hexdigest()==r['DEF_SHA256']; s=raw.decode('latin1'); b=sections(s); assert fields(b[3],'name')[0].strip()==r['Abs_Material_ID']; assert fields(b[3],'profile')==['homogenous']; assert len(fields(b[3],'Nt(uniform)'))==1; d={'Run_ID':r['Run_ID'],'family':r['Abs_Family'],'absorber':r['Abs_Material_ID'],'Nt_cm3':val(b[3],'Nt(uniform)')/1e6,'Cr_cm3_s':val(b[3],'K_rad')*1e6}
   for j in (2,4):
    d[f'interface{j}_N_cm2']=val(b[j],'N')/1e4
    for k in ('sigma_nleft','sigma_nright','sigma_pleft','sigma_pright'): d[f'interface{j}_{k}_cm2']=val(b[j],k)*1e4
   audit.append(d); defs[r['Run_ID']]=s
  write(o/'P1_Parameter_Audit.csv',audit); chosen=[]
  for family in sorted({lookup[r['Run_ID']]['Abs_Family'] for r in rank}):
   rr=sorted([r for r in rank if lookup[r['Run_ID']]['Abs_Family']==family],key=lambda r:(float(r['eta']),r['Run_ID'])); chosen.append(rr[len(rr)//2])
  assert len(chosen)==3,len(chosen); write(o/'Selected.csv',chosen)
  template=member(z,'R36_Pilot4_V12.script').decode().split('\n\n')[0]; parser=member(z,'scaps_iv_parser.py'); (o/'scaps_iv_parser.py').write_bytes(parser); jobs=[]; script=[]
  for r in chosen:
   for level,nt,sig in [('L',1e14,1e-17),('M',1e15,1e-16),('H',1e16,1e-15)]:
    b=sections(defs[r['Run_ID']]); b[3]=change(b[3],'Nt(uniform)',nt*1e6,(0,5,6));
    for k in ('Nleft','Nright'): b[3]=change(b[3],k,nt*1e6)
    for j in (2,4):
     assert val(b[j],'N')>0
     for k in ('sigma_nleft','sigma_nright','sigma_pleft','sigma_pright'): b[j]=change(b[j],k,sig/1e4)
    name=r['Run_ID'].replace('R36','R45').replace('P1','P2'+level); (o/'def'/f'{name}.def').write_bytes(''.join(b).encode('latin1')); script.append(template.replace('R36_001_P1',name).replace('1.2','1.4').replace('_V12','_V14')); jobs.append(dict(r,level=level,Nt_floor_cm3=nt,sigma_floor_cm2=sig,stem=name+'_V14'))
  write(o/'Pilot_manifest.csv',jobs); (o/'script'/'Run45_Pilot.script').write_text('\n\n'.join(script)+'\n',encoding='ascii'); print('Prepared',len(audit),'P1 records and',len(jobs),'pilot jobs')
 if a.results:
  import importlib.util
  spec=importlib.util.spec_from_file_location('ivparser',o/'scaps_iv_parser.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); result=[]
  for j in jobs:
   stem=j['stem']; root=Path(a.results); iv=list(root.rglob(stem+'.iv')); txt=list(root.rglob(stem+'.txt')); d=dict(j)
   try:
    assert len(iv)==len(txt)==1,'missing or duplicate outputs'; d.update(mod.audit(iv[0],txt[0])); d['delta_PCE_pp']=d['SCAPS_PCE']-float(j['eta']); d['SQ_ratio']=d['SCAPS_PCE']/float(j['SQ_reference_pct'])
   except Exception as e: d.update(SCAPS_Status='Review_required',Notes=str(e))
   result.append(d)
  write(o/'Pilot_results.csv',result); print('Audited',len(result),'jobs; no automatic final floor selection')
if __name__=='__main__': main()
