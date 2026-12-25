from pathlib import Path
import pandas as pd, re, math, hashlib, json, argparse, zipfile
ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('data')); ap.add_argument('--defs',type=Path,default=Path('data/Source_DEF/def')); ap.add_argument('--out',type=Path,default=Path('results/Run55_P1')); a=ap.parse_args()
D=a.data; F=a.defs; O=a.out
sha=lambda b:hashlib.sha256(b).hexdigest()
s=pd.read_csv(D/'Run55_P0_Source_Index.csv'); h=pd.read_csv(D/'Run36_Layer_sources.csv'); hist=pd.read_csv(D/'Run36_Simulation_manifest.csv'); sel=pd.read_csv(D/'Run54_Matched_Random20.csv')
assert sha((D/'Run54_Matched_Random20.csv').read_bytes())==json.loads((D/'Run54_Metadata.json').read_text())['selected_csv_sha256']
assert len(sel)==20 and sel.Candidate_ID.nunique()==20 and sel.Abs_log10_NA.eq(19).all() and sel.Abs_log10_Nt.eq(14).all() and sel.Abs_Thickness_nm.between(900,1200).all() and sel.Matched_Support.all() and sel.Abs_Material_ID.value_counts().max()<=2
for r in s.itertuples(): assert sha((F/Path(r.DEF_File).name).read_bytes())==r.DEF_SHA256
roles=['HTL','Abs','ETL']; keys=['Thickness_nm','Eg_eV','Chi_eV','Eps_r','mu_n','mu_p','log10_NA','log10_Nt']
def parts(t): return re.split(r'(?m)^layer\s*$',t)
def read(f): return (F/Path(f).name).read_text(encoding='latin1')
def split(t): return t.split('interface properties',1)
def val(t,k): return float(re.search(r'(?m)^'+re.escape(k)+r'\s*:\s*([^\s]+)',t)[1])
def patch(t,k,v,idx,fmt):
 pat=r'(?m)^('+re.escape(k)+r'\s*:)([^\n]+)'; matches=list(re.finditer(pat,t)); assert len(matches)==1,(k,len(matches)); m=matches[0]; body=m[2]; tokens=list(re.finditer(r'\S+',body));
 for j in reversed(idx):
  z=tokens[j]; body=body[:z.start()]+(fmt%v)+body[z.end():]
 return t[:m.start(2)]+body+t[m.end(2):]
def norm(t):return [' '.join(x.split()) for x in t.splitlines() if x.strip()]
def build(r):
 out=[template[0]]; sources=[]; audits=[]; B=None
 for i,role in enumerate(roles,1):
  mat=r[f'{role}_Material_ID']; ps=r[f'{role}_ParamSet_ID']; donor=s[(s[f'{role}_Material_ID']==mat)&(s[f'{role}_ParamSet_ID']==ps)].sort_values('Master_Row_ID').iloc[0]; t=split(parts(read(donor.DEF_File))[i])[0];
  get=lambda k:float(r[f'{role}_{k}']); dop='ND' if role=='ETL' else 'NA'; dk='Nd(uniform)' if role=='ETL' else 'Na(uniform)'
  assert re.search(r'(?m)^name\s*:\s*(.+)$',t)[1].strip()==mat,(role,mat)
  for k,field,factor in [('Eg_eV','Eg',1),('Chi_eV','chi',1),('Eps_r','eps',1),('mu_n','mu_n',1e-4),('mu_p','mu_p',1e-4)]: assert math.isclose(val(t,field),get(k)*factor,rel_tol=1e-6),(mat,k)
  t=patch(t,'d',get('Thickness_nm')*1e-9,[0],'%.3e'); t=patch(t,dk,10**(get('log10_'+dop)+6),[0,1,5,6],'%.6e'); nt=10**(get('log10_Nt')+6); t=patch(t,'Nt(uniform)',nt,[0,5,6],'%.6e')
  for k in ['Nleft','Nright']:t=patch(t,k,nt,[0],'%.3e')
  nc,nv=val(t,'Nc'),val(t,'Nv')
  if role=='Abs':
   c=299792458.; kb=1.380649e-23; q=1.602176634e-19; hp=6.62607015e-34
   B=float('%.2e'%(2*math.pi*c*kb*300*(get('Eg_eV')*q)**2/((hp*c)**3*val(t,'d')*nc*nv)*1e6)); t=patch(t,'K_rad',B*1e-6,[0,5,6],'%.6e')
  sources.append(dict(Role=role,Material=mat,ParamSet=ps,Donor_Master_Row_ID=donor.Master_Row_ID,Donor_DEF_SHA256=donor.DEF_SHA256,Donor_batch=donor.Rebuild_batch,Nc_cm3=nc/1e6,Nv_cm3=nv/1e6))
  vals=[('Thickness_nm',val(t,'d')*1e9),('Eg_eV',val(t,'Eg')),('Chi_eV',val(t,'chi')),('Eps_r',val(t,'eps')),('mu_n',val(t,'mu_n')*1e4),('mu_p',val(t,'mu_p')*1e4),('log10_'+dop,math.log10(val(t,dk))-6),('log10_Nt',math.log10(val(t,'Nt(uniform)'))-6)]
  for k,v in vals: audits.append(dict(Descriptor=role+'_'+k,Expected=get(k),Readback=v,Match=math.isclose(get(k),v,rel_tol=1e-6,abs_tol=1e-9)))
  nxt=r[f'{roles[i]}_Material_ID'] if i<3 else 'FTO'; interface=split(template[i])[1]; interface=re.sub(r'(?m)^interfacename\s*:.*$',f'interfacename : {mat} / {nxt}',interface); out.append(t+'interface properties'+interface)
 out.append(template[4]); return '\nlayer'.join(out),sources,audits,B

template=parts(read('R36_001_P1.def')); replay=[]
for _,r in hist.iterrows():
 raw=(F/r.DEF_File).read_bytes(); assert sha(raw)==r.DEF_SHA256
 t,ss,aa,b=build(r); old=parts(raw.decode('latin1').replace('\r\n','\n')); new=parts(t)
 match=all(norm(x)==norm(y) for x,y in zip(old[1:],new[1:])) and norm(old[0].split('\nback contact')[1])==norm(new[0].split('\nback contact')[1]);
 hh=h[h.Run_ID==r.Run_ID].set_index('Role'); donor_ok=all(x['Donor_Master_Row_ID']==hh.loc[x['Role'],'Donor_Master_Row_ID'] for x in ss)
 replay.append(dict(Run_ID=r.Run_ID,Physical_text_match=match,Donor_match=donor_ok,B_match=math.isclose(b,r.Cr_cm3_s,rel_tol=1e-10),Raw24_match=all(x['Match'] for x in aa)))
 if not match:
  import difflib
  print(r.Run_ID,'\n'.join(difflib.unified_diff(norm('\n'.join(old[1:])),norm('\n'.join(new[1:]))))[:2000])
O.mkdir(parents=True,exist_ok=True); pd.DataFrame(replay).to_csv(O/'Run55_Historical_Replay.csv',index=False); print(pd.DataFrame(replay).iloc[:,1:].sum()); assert len(replay)==52 and pd.DataFrame(replay).iloc[:,1:].all().all()
(O/'def').mkdir(exist_ok=True); (O/'script').mkdir(exist_ok=True); manifest=[]; sources=[]; audits=[]
for i,(_,r) in enumerate(sel.iterrows(),1):
 rid=f'R55_{i:03d}_P1'; t,ss,aa,b=build(r); assert all(x['Match'] for x in aa); raw=t.replace('\n','\r\n').encode('latin1'); (O/'def'/f'{rid}.def').write_bytes(raw); common=dict(Run_ID=rid,Candidate_ID=r.Candidate_ID); sources.extend(dict(x,**common) for x in ss); audits.extend(dict(x,**common) for x in aa); ab=ss[1]; manifest.append(dict(r.to_dict(),Run_ID=rid,Mode='P1',DEF_File=rid+'.def',DEF_SHA256=sha(raw),Nc_cm3=ab['Nc_cm3'],Nv_cm3=ab['Nv_cm3'],Cr_cm3_s=b,Nominal_V2=1.2,IV_file=rid+'_V12.iv',TXT_file=rid+'_V12.txt',SCAPS_Status='Not_run'))
for name,rows in [('Simulation_manifest',manifest),('Layer_sources',sources),('Raw24_audit',audits)]:pd.DataFrame(rows).to_csv(O/f'Run55_{name}.csv',index=False)
for name,rows in [('Pilot3',manifest[:3]),('Remaining17',manifest[3:])]:
 text=''
 for r in rows:
  rid=r['Run_ID']; text+=f'clear simulations\nload definitionfile {rid}.def\naction iv.startV 0\naction iv.stopV 1.2\naction iv.increment 0.02\naction iv.stopafterVoc 1\naction iv.checkaction 1\naction cv.checkaction 0\naction cf.checkaction 0\naction qe.checkaction 0\ncalculate singleshot\nsave results.iv {rid}_V12.iv\nget characteristics.voc xvalue\nget characteristics.jsc yvalue\nget characteristics.ff zvalue\nget characteristics.eta uvalue\nsave scriptvariables {rid}_V12.txt\n\n'
 (O/'script'/f'Run55_{name}_V12.script').write_bytes(text.replace('\n','\r\n').encode('ascii'))
(O/'Run55_Preparation_Metadata.json').write_text(json.dumps(dict(status='definitions_generated_not_simulated',historical_replay=52,devices=20,Raw24_checks=len(audits),donor_rule='minimum Master_Row_ID among hash-verified matching profiles',temperature_K=300,scan_V=[0,1.2],step_V=.02,source_index_sha256=sha((D/'Run55_P0_Source_Index.csv').read_bytes()),selection_sha256=sha((D/'Run54_Matched_Random20.csv').read_bytes())),indent=2))
print('PASS: 20 definitions, 60 layers, 480 descriptors')
