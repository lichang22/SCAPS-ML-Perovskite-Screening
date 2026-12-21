import zipfile,re,csv,sys,os
from pathlib import Path
z=zipfile.ZipFile(sys.argv[1]); out=Path(sys.argv[2] if len(sys.argv)>2 else 'Run43_02_Results');out.mkdir(exist_ok=True,parents=True)
rows=[]; allrows=[]
for n in z.namelist():
 if not n.endswith('.iv'):continue
 name=os.path.basename(n); m=re.search(r'(M\d+)\s*_?([A-E])',name); target=m.groups()
 blocks=re.split(r'(?=SCAPS 3\.3\.07 ELIS-UGent:)',z.read(n).decode('latin1'))
 for k,b in enumerate(blocks):
  p=re.search(r'problem definition file\s*:\s*([^\r\n]+)',b)
  if not p:continue
  d=p[1].split('\\')[-1]; mm=re.search(r'(M\d+)_([A-E]|P1)(?:_|\.)',d)
  if not mm:continue
  actual=(mm[1], 'A' if mm[2]=='P1' else mm[2]); a=[]
  for line in b.splitlines():
   t=line.split()
   if len(t)!=11:continue
   try:a.append(tuple(map(float,t)))
   except ValueError:pass
  if not a:continue
  roots=[v-j*(w-v)/(h-j) for (v,j,*_),(w,h,*__) in zip(a,a[1:]) if j<0 and h>=0 and w>v];
  def val(key):
   r=re.search(r'^'+key+r'\s*=\s*([-+\d.eE]+)',b,re.M);return float(r[1]) if r else None
  voc=val('Voc'); root=roots[0] if len(roots)==1 else None
  r=dict(file=name,block=k,definition=d,device=actual[0],group=actual[1],match_filename=actual==target,points=len(a),vmax=a[-1][0],j_end=a[-1][1],jsc=-a[0][1] if a[0][0]==0 else None,voc_report=voc,voc_cross=root,delta_v=voc-root if voc is not None and root is not None else None,roots=len(roots),ff_report=val('FF'),pce_report=val('eta'),status='no_crossing' if not roots else 'multiple_crossings' if len(roots)>1 else 'near_zero_current' if abs(a[0][1])<1e-6 else 'crossing')
  allrows.append(r)
  if actual==target:rows.append(r)
# last matching block in each export, not last curve blindly
selected={}
for r in rows:selected[r['file']]=r
for f,data in [('JV_All_Blocks.csv',allrows),('JV_Zero_Crossing_Audit.csv',list(selected.values()))]:
 with (out/f).open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(allrows[0]));w.writeheader();w.writerows(data)
for r in selected.values():print(r['file'],r['block'],r['points'],r['vmax'],r['jsc'],r['voc_report'],r['voc_cross'],r['status'])
