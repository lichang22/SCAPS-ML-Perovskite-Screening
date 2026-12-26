import csv,hashlib,re,math,difflib,zipfile,sys
from pathlib import Path
src=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
for d in ['def','scripts','audit']: (out/d).mkdir(exist_ok=True)
rows=list(csv.DictReader((src/'EXP10_Selected_Donors.csv').open(encoding='utf-8-sig')))
texts={}
for r in rows:
 p=src/r['Extracted_DEF']; assert hashlib.sha256(p.read_bytes()).hexdigest()==r['DEF_SHA256'].lower(); texts[r['Donor_Role']]=p.read_bytes().decode('latin1').replace('\r\n','\n')
def layer(t,n):
 return re.search(r'(?ms)^layer\n\nname : '+re.escape(n)+r'\n.*?(?=^interface properties|^front contact)',t).group()
def scalar(t,k,v):
 t,n=re.subn(r'(?m)^('+re.escape(k)+r'\s*:\s*)[-+\d.eE]+',lambda m:m[1]+f'{v:.9e}',t); assert n==1,(k,n); return t
def graded(t,k,v):
 def f(m):
  a=m[2].split(); assert len(a)==9; a[0]=a[5]=a[6]=f'{v:.9e}'; return m[1]+'\t'+'\t'.join(a)+'\t'+m[3]
 t,n=re.subn(r'(?m)^('+re.escape(k)+r'\s*:)[ \t]*(.*?)[ \t]*(\[[^\n]+\])$',f,t); assert n==1,(k,n); return t
params={'CFTS':(100,1.3,3.3,9,2.2e18,1.8e19,21.98,21.98,1e18,0,1e15),'CsSnI3':(1000,1.3,3.6,9.93,1e19,1e18,1500,585,1e20,0,1e13),'PCBM':(30,2,3.9,3.9,2.5e21,2.5e21,.2,.2,0,2.93e17,1e15),'ITO':(500,3.5,4,9,2.2e18,1.8e19,20,10,0,1e21,1e15)}
B=2*math.pi*299792458*1.380649e-23*300*(1.3*1.602176634e-19)**2/((6.62607015e-34*299792458)**3*1e-6*1e25*1e24)*1e6
B=float(f'{B:.2e}'); base=texts['Abs']; header=base.split('\nlayer\n',1)[0]+'\n'; header=scalar(header,'Fi_m',5.9)
front='front contact'+base.split('\nfront contact',1)[1]; iface=re.search(r'(?ms)^interface properties\n.*?(?=^layer)',base).group(); bare=re.search(r'(?ms)^interface properties\n\ninterfacename : C60 / FTO\n.*?(?=^layer)',base).group()
audit=[]; defs={}
for mode in ['P0','P1','P2H']:
 parts=[header];
 for name,role,old in [('CFTS','HTL','CFTS'),('CsSnI3','Abs','CsSnI3'),('PCBM','ETL','PCBM'),('ITO','Abs','FTO')]:
  t=layer(texts[role],old).replace('name : '+old+'\n','name : '+name+'\n',1)
  d,eg,chi,eps,nc,nv,mn,mp,na,nd,nt=params[name]; nt=max(nt,1e16) if name=='CsSnI3' and mode=='P2H' else nt
  vals={'Eg':eg,'chi':chi,'eps':eps,'Nc':nc*1e6,'Nv':nv*1e6,'mu_n':mn*1e-4,'mu_p':mp*1e-4,'Na(uniform)':na*1e6,'Nd(uniform)':nd*1e6,'Nt(uniform)':nt*1e6,'K_rad':B*1e-6 if name=='CsSnI3' and mode!='P0' else 0}
  t=scalar(t,'d',d*1e-9); t=scalar(t,'Nleft',nt*1e6); t=scalar(t,'Nright',nt*1e6)
  audit.append([mode,name,'d',d*1e-9,'m'])
  for k,v in vals.items():
   t=graded(t,k,v); audit.append([mode,name,k,v,'SCAPS SI'])
  parts.append(t)
  if name in ['CFTS','CsSnI3']:
   label='CFTS / CsSnI3' if name=='CFTS' else 'CsSnI3 / PCBM'; it=re.sub(r'(?m)^interfacename : .*','interfacename : '+label,iface); den=1e14 if name=='CFTS' else 1e12; it=scalar(it,'N',den); audit.append([mode,label,'N',den,'m^-2'])
   for k in ['sigma_nleft','sigma_nright','sigma_pleft','sigma_pright']:
    v=1e-19 if mode=='P2H' else 1e-23; it=scalar(it,k,v); audit.append([mode,label,k,v,'m^2'])
   parts.append(it)
  elif name=='PCBM': parts.append(bare.replace('C60 / FTO','PCBM / ITO'))
 parts.append(front); t='\n'.join(parts); defs[mode]=t
 assert re.findall(r'(?m)^name : (.*)$',t)==list(params)
 (out/'def'/f'R60_EXP10_{mode}.def').write_bytes(t.replace('\n','\r\n').encode('latin1'))
 stem=f'R60_EXP10_{mode}'; script=f'''clear simulations
load definitionfile {stem}.def
action iv.startV 0
action iv.stopV 1.2
action iv.increment 0.01
action iv.stopafterVoc 1
action iv.checkaction 1
action cv.checkaction 0
action cf.checkaction 0
action qe.checkaction 0
calculate singleshot
save results.iv {stem}.iv
get characteristics.voc xvalue
get characteristics.jsc yvalue
get characteristics.ff zvalue
get characteristics.eta uvalue
save scriptvariables {stem}.txt
'''; (out/'scripts'/f'{stem}.script').write_bytes(script.replace('\n','\r\n').encode())
(out/'scripts'/'R60_EXP10_All.script').write_bytes(b''.join((out/'scripts'/f'R60_EXP10_{m}.script').read_bytes()+b'\r\n' for m in defs))
with (out/'audit'/'EXP10_Parameter_Audit.csv').open('w',newline='') as f: w=csv.writer(f); w.writerow(['mode','layer','parameter','value','unit']); w.writerows(audit)
diff='';
for a,b,n in [('P0','P1',1),('P1','P2H',11)]:
 changes=[x for x in difflib.ndiff(defs[a].splitlines(),defs[b].splitlines()) if x.startswith('- ')]; assert len(changes)==n,(a,b,len(changes)); diff+=''.join(difflib.unified_diff(defs[a].splitlines(True),defs[b].splitlines(True),a,b))
(out/'audit'/'EXP10_DEF_Diff.txt').write_text(diff)
(out/'audit'/'EXP10_Notes.txt').write_text(f'Input: previously transcribed Table 4 and Table 1, not independently rechecked against PDF this turn. Table 4 preferred over conflicting prose. B={B:.2e} cm3/s. Front contact 4.28 eV inherited; back 5.9 eV. Bulk capture cross sections, defect energies, optical model, contact velocities and absent PCBM/ITO interface recombination inherited. Interface density from prior transcription; baseline sigma 1e-19 cm2 inherited, not verified literature value. No experimental validation. SCAPS execution not tested.\n')
print('SHA verified',len(rows),'B',B,'audit',len(audit),'diff checks PASS')
