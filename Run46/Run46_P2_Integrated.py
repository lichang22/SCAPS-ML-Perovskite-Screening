import argparse,zipfile,hashlib,re,difflib
from pathlib import Path
from Run45_P2_Integrated import member,rows,write,sections,change,val,fields

def main():
 p=argparse.ArgumentParser(); p.add_argument('--p1',default='Run36_SCAPS_P1.zip'); p.add_argument('--supp',default='Supplementary_Datasets_S1-S7.zip'); p.add_argument('--out',default='Run46'); p.add_argument('--results'); a=p.parse_args(); o=Path(a.out); o.mkdir(exist_ok=True); (o/'def').mkdir(exist_ok=True); (o/'script').mkdir(exist_ok=True)
 with zipfile.ZipFile(a.p1) as z,zipfile.ZipFile(a.supp) as q:
  rank=rows(q,'Run36_Strict_Primary_Ranking38.csv'); final={r['Run_ID']:r for r in rows(q,'Run36_Final_Device_Results52.csv')}; hist=next(r for r in rows(q,'Run36_4_Device_Comparison.csv') if r['device']=='B01'); jobs=[]; scripts=[]; diffs=[]
  selected=[(final[r['Run_ID']],'formal') for r in rank]+[(final['R36_052_P1'],'exploratory')]; assert len(selected)==39
  sources=[(r,group,member(z,r['DEF_File']),r['DEF_SHA256']) for r,group in selected]; sources.append((dict(Run_ID='Rank6_B01',Candidate_ID=hist['candidate_id'],Abs_Material_ID=hist['absorber'],Abs_Eg_eV=hist['Eg_eV'],eta=hist['eta'],SQ_reference_pct=hist['SQ_reference_pct'],DEF_File=hist['DEF_file']),'historical',member(q,hist['DEF_file']),hist['DEF_sha256']))
  assert len({r['Candidate_ID'] for r,g,raw,h in sources})==40
  template=member(z,'R36_Pilot4_V12.script').decode().replace('\r\n','\n').split('\n\n')[0]
  for r,g,raw,h in sources:
   assert hashlib.sha256(raw).hexdigest()==h; s=raw.decode('latin1'); b=sections(s); assert fields(b[3],'name')[0].strip()==r['Abs_Material_ID']; assert fields(b[3],'profile')==['homogenous']; oldnt=val(b[3],'Nt(uniform)'); b[3]=change(b[3],'Nt(uniform)',1e20,(0,5,6));
   for k in ('Nleft','Nright'): b[3]=change(b[3],k,1e20)
   for j in (2,4):
    assert val(b[j],'N')>0
    for k in ('sigma_nleft','sigma_nright','sigma_pleft','sigma_pright'): b[j]=change(b[j],k,1e-21)
   new=''.join(b); name=r['Run_ID'].replace('R36','R46').replace('_P1','_P2') if g!='historical' else 'R46_Rank6_P2'; data=new.encode('latin1'); (o/'def'/f'{name}.def').write_bytes(data); diff=list(difflib.unified_diff(s.splitlines(),new.splitlines(),fromfile=r['DEF_File'],tofile=name+'.def',n=0)); diffs.extend(diff); assert all(line[1:].split(':')[0].strip() in ('Nt(uniform)','Nleft','Nright','sigma_nleft','sigma_nright','sigma_pleft','sigma_pright') for line in diff if line.startswith(('+','-')) and not line.startswith(('+++','---'))); scripts.append(template.replace('R36_001_P1',name).replace('1.2','1.4').replace('_V12','_V14')); jobs.append(dict(r,cohort=g,stem=name+'_V14',P2_DEF_SHA256=hashlib.sha256(data).hexdigest(),P1_DEF_SHA256=h,Nt_floor_cm3=1e14,sigma_floor_cm2=1e-17))
  write(o/'Manifest.csv',jobs); (o/'DEF_diff.txt').write_text('\n'.join(diffs)); (o/'script'/'Run46_P2.script').write_text('\n\n'.join(scripts)+'\n',encoding='ascii'); (o/'scaps_iv_parser.py').write_bytes(member(z,'scaps_iv_parser.py')); print('Prepared',len(jobs),'unique devices')
 if a.results:
  import importlib.util
  spec=importlib.util.spec_from_file_location('parser',o/'scaps_iv_parser.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); result=[]
  for j in jobs:
   d=dict(j); root=Path(a.results); iv=list(root.rglob(j['stem']+'.iv')); txt=list(root.rglob(j['stem']+'.txt'))
   try:
    assert len(iv)==len(txt)==1,'missing or duplicate output'; d.update(mod.audit(iv[0],txt[0])); d['delta_PCE_pp']=d['SCAPS_PCE']-float(j['eta']); d['SQ_ratio']=d['SCAPS_PCE']/float(j['SQ_reference_pct']); d['physical_flag']=d['SCAPS_Voc']>=float(j['Abs_Eg_eV']) or d['SQ_ratio']>1
   except Exception as e: d.update(SCAPS_Status='Review_required',Notes=str(e))
   result.append(d)
  write(o/'Results.csv',result)
if __name__=='__main__': main()
