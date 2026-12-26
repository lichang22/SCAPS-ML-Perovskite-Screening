from pathlib import Path
import pandas as pd, re, hashlib, argparse, difflib
p=argparse.ArgumentParser();p.add_argument('--p1',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();o=a.out
for d in ['def','script']:(o/d).mkdir(parents=True,exist_ok=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
m=pd.read_csv(a.p1/'Run55_Simulation_manifest.csv');assert len(m)==20 and m.Candidate_ID.nunique()==20
rows=[]; audits=[];diff=[]
for r in m.to_dict('records'):
 old=r['Run_ID'];new=old.replace('R55_','R56_').replace('_P1','_P2H');raw=(a.p1/'def'/r['DEF_File']).read_bytes();assert sha(raw)==r['DEF_SHA256'];s=raw.decode('latin1'); b=re.split(r'(?m)(^layer\r?\n)',s);assert len(b)==9
 targets=[]
 for j in [2,4]:
  assert 'interface properties' in b[j]; t=b[j].split('interface properties',1); assert float(re.search(r'(?m)^N\s*:\s*(\S+)',t[1])[1])>0
  for k in ['sigma_nleft','sigma_nright','sigma_pleft','sigma_pright']:targets.append((j,k,1e-19,[0],1e4))
 targets += [(4,'Nt(uniform)',1e22,[0,5,6],1e-6),(4,'Nleft',1e22,[0],1e-6),(4,'Nright',1e22,[0],1e-6)]
 for j,k,floor,idx,scale in targets:
  pat=r'(?m)^('+re.escape(k)+r'\s*:[ \t]*)([^\r\n]+)';ms=list(re.finditer(pat,b[j]));assert len(ms)==1;z=ms[0];body=z[2];tokens=list(re.finditer(r'\S+',body));
  for i in reversed(idx):
   tok=tokens[i];x=float(tok[0]);y=max(x,floor);body=body[:tok.start()]+('%.6e'%y)+body[tok.end():];audits.append(dict(Candidate_ID=r['Candidate_ID'],Run_ID=new,section=j,field=k,index=i,P1_value=x*scale,P2H_value=y*scale))
  b[j]=b[j][:z.start(2)]+body+b[j][z.end(2):]
 t=''.join(b); changes=list(difflib.unified_diff(s.splitlines(),t.splitlines(),fromfile=old,tofile=new,n=0));assert all(l[1:].split(':')[0].strip() in {x[1] for x in targets} for l in changes if l.startswith(('+','-')) and not l.startswith(('+++','---')));diff+=changes
 data=t.encode('latin1');(o/'def'/f'{new}.def').write_bytes(data);rows.append(dict(r,P1_DEF_SHA256=sha(raw),Run_ID=new,Mode='P2H',DEF_File=new+'.def',DEF_SHA256=sha(data),Nominal_V2=1.4,IV_file=new+'_V14.iv',TXT_file=new+'_V14.txt',Abs_log10_Nt=16))
assert len(audits)==260
pd.DataFrame(rows).to_csv(o/'Manifest.csv',index=False);pd.DataFrame(audits).to_csv(o/'Parameter_Audit.csv',index=False);(o/'DEF_diff.txt').write_text('\n'.join(diff))
for label,rr in [('Pilot3',rows[:3]),('Remaining16',[r for r in rows[3:] if '_008_' not in r['Run_ID']]),('Isolated008',[r for r in rows if '_008_' in r['Run_ID']])]:
 text=''
 for r in rr:
  n=r['Run_ID'];text+=f'clear simulations\nload definitionfile {n}.def\naction iv.startV 0\naction iv.stopV 1.4\naction iv.increment 0.02\naction iv.stopafterVoc 1\naction iv.checkaction 1\naction cv.checkaction 0\naction cf.checkaction 0\naction qe.checkaction 0\ncalculate singleshot\nsave results.iv {n}_V14.iv\nget characteristics.voc xvalue\nget characteristics.jsc yvalue\nget characteristics.ff zvalue\nget characteristics.eta uvalue\nsave scriptvariables {n}_V14.txt\n\n'
 (o/'script'/f'Run56_{label}_V14.script').write_bytes(text.replace('\n','\r\n').encode('ascii'))
print('20 definitions; 260 floor checks')
