import argparse,csv,zipfile,hashlib,re,difflib,io
from pathlib import Path
from collections import Counter
from Run45_P2_Integrated import sections,change,val,fields,write,member

def sha(b): return hashlib.sha256(b).hexdigest()
def main():
 p=argparse.ArgumentParser(); p.add_argument('--prepared',default='data/Run46_Prepared.zip'); p.add_argument('--manifest',default='data/Run46_Manifest.csv'); p.add_argument('--out',default='results/Run49_P2H'); a=p.parse_args()
 o=Path(a.out); jobs=[]; audit=[]; diffs=[]; outputs={}
 with open(a.manifest,encoding='utf-8-sig',newline='') as f: records=list(csv.DictReader(f))
 assert len(records)==len({r['Candidate_ID'] for r in records})==40
 assert Counter(r['cohort'] for r in records)=={'formal':38,'exploratory':1,'historical':1}
 with zipfile.ZipFile(a.prepared) as z:
  script=member(z,'Run46_P2.script').decode('ascii')
  for r in records:
   assert float(r['Nt_floor_cm3'])==1e14 and float(r['sigma_floor_cm2'])==1e-17
   old=r['stem'].removesuffix('_V14'); name=old.replace('R46_','R49_',1).replace('_P2','_P2H'); raw=member(z,old+'.def'); assert sha(raw)==r['P2_DEF_SHA256'],old
   s=raw.decode('latin1'); b=sections(s); before=b.copy(); assert fields(b[3],'name')[0].strip()==r['Abs_Material_ID']; assert fields(b[3],'profile')==['homogenous']
   targets=[(3,'Nt(uniform)',1e22,(0,5,6),1e-6),(3,'Nleft',1e22,(0,),1e-6),(3,'Nright',1e22,(0,),1e-6)]
   for j in (2,4):
    assert val(b[j],'N')>0
    targets.extend((j,k,1e-19,(0,),1e4) for k in ('sigma_nleft','sigma_nright','sigma_pleft','sigma_pright'))
   for j,k,floor,idx,scale in targets:
    def nums(t): return [float(x) for x in fields(t,k)[0].split('[')[0].split()]
    prev=nums(b[j]); b[j]=change(b[j],k,floor,idx); now=nums(b[j]); assert len(prev)==len(now)
    for i,(x,y) in enumerate(zip(prev,now)):
     assert y==(max(x,floor) if i in idx else x),(old,j,k,i,x,y)
     if i in idx: audit.append(dict(Candidate_ID=r['Candidate_ID'],stem=name+'_V14',section=j,field=k,index=i,P2L_value=x*scale,P2H_value=y*scale,unit='cm^-3' if j==3 else 'cm^2'))
   new=''.join(b); data=new.encode('latin1'); outputs[name+'.def']=data
   diff=list(difflib.unified_diff(s.splitlines(),new.splitlines(),fromfile=old+'.def',tofile=name+'.def',n=0)); diffs.extend(diff)
   assert all(line[1:].split(':')[0].strip() in {t[1] for t in targets} for line in diff if line.startswith(('+','-')) and not line.startswith(('+++','---')))
   assert script.count('load definitionfile '+old+'.def')==1
   script=script.replace(old,name)
   jobs.append(dict(r,P2L_stem=r['stem'],P2L_DEF_SHA256=sha(raw),stem=name+'_V14',P2H_DEF_SHA256=sha(data),Nt_floor_cm3=1e16,sigma_floor_cm2=1e-15))
  assert len(outputs)==40 and len(audit)==520
  assert len(re.findall(r'^load definitionfile R49_.*_P2H\.def\s*$',script,re.M))==40
  assert len(re.findall(r'^action iv\.increment 0\.02\s*$',script,re.M))==40
  assert len(re.findall(r'^action iv\.stopV 1\.4\s*$',script,re.M))==40
  (o/'def').mkdir(parents=True,exist_ok=False); (o/'script').mkdir()
  for name,data in outputs.items(): (o/'def'/name).write_bytes(data)
  (o/'script'/'Run49_P2H.script').write_text(script,encoding='ascii'); write(o/'Manifest.csv',jobs); write(o/'Parameter_Audit.csv',audit); (o/'DEF_diff.txt').write_text('\n'.join(diffs))
  (o/'scaps_iv_parser.py').write_bytes(member(z,'scaps_iv_parser.py'))
 print('Prepared',len(jobs),'devices;',len(audit),'parameter checks; cohorts:',Counter(r['cohort'] for r in jobs))
if __name__=='__main__': main()
