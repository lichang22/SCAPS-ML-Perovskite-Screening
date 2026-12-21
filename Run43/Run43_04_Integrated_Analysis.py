import csv,re,zipfile,sys,math,bisect
from pathlib import Path
z=zipfile.ZipFile(sys.argv[1]); assert z.testzip() is None
out=Path(sys.argv[4]);out.mkdir(parents=True,exist_ok=True)
q=1.602176634e-19; h=6.62607015e-34;c=299792458
D={}; Q={}; G={}; E={}; audit=[]; dif=[]; spec=[]
def key(s):
 m=re.search(r'(M\d+)\s*_?(P1|[A-E])',s);return (m[1], 'A' if m[2]=='P1' else m[2]) if m else None
def write(n,rows):
 if not rows:return
 fields=list(dict.fromkeys(k for r in rows for k in r));f=(out/n).open('w',newline='');w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows);f.close()
def nums(s):
 try:return [float(x) for x in s.split()]
 except ValueError:return []
for l in Path(sys.argv[2]).read_text(encoding='latin1').splitlines():
 a=nums(l)
 if len(a)==2:spec.append(a)
assert abs(sum(p for x,p in spec)-1000)<.01
for n in sorted(z.namelist()):
 ext=Path(n).suffix; k=key(Path(n).name)
 if not k or ext not in ['.def','.qe','.gen','.eb']:continue
 t=z.read(n).decode('latin1')
 if ext=='.def':D[k]=t;continue
 matches=[]
 for i,b in enumerate(re.split(r'(?=SCAPS 3\.3\.07 ELIS-UGent:)',t)):
  m=re.search(r'problem definition file\s*:\s*([^\r\n]+)',b)
  if not m or key(m[1].split('\\')[-1])!=k:continue
  a=[nums(l) for l in b.splitlines()]; a=[r for r in a if (len(r)==3 if ext=='.qe' else len(r)>=6 if ext=='.gen' else len(r)==23)]
  if a:matches.append((i,a,b))
 if not matches:continue
 i,a,b=matches[-1]; audit.append(dict(device=k[0],group=k[1],type=ext,file=n,block=i,points=len(a),matching_blocks=len(matches)))
 if ext=='.qe':Q[k]=a
 elif ext=='.gen':G[k]=a
 else:E[k]=a
jv={}
for r in csv.DictReader(open(sys.argv[3])):
 k=(r['device'],r['group']);
 if k not in jv or float(r['vmax'])>float(jv[k]['vmax']):jv[k]=r
qe=[]; gen=[]; rec=[]; bands=[]; contacts=[]; summary=[]
def integ(a,col,lo,hi):
 # integrate only positive-width segments, split at boundaries; duplicate interface nodes retained
 s=0
 for r,t in zip(a,a[1:]):
  x,y=r[0],t[0];u,v=max(x,lo),min(y,hi)
  if v>u and y>x:s+=(v-u)*(2*r[col]+(t[col]-r[col])*(u+v-2*x)/(y-x))/2
 return s*q*.1 # um -> cm and A -> mA: 1e-4 * 1e3
for k,t in sorted(D.items()):
 base=dict(device=k[0],group=k[1]); layers=re.split(r'(?m)^layer\s*$',t)[1:]; bounds=[0]; names=[]
 for l in layers:
  names.append(re.search(r'(?m)^name\s*:\s*(.*)',l)[1].strip());bounds.append(bounds[-1]+float(re.search(r'(?m)^d\s*:\s*([\d.eE+-]+)',l)[1])*1e6)
 assert len(names)==4
 # compare full non-comment parameter lines, preserving changed values for manual review
 if k[1]!='A':
  import difflib
  clean=lambda s:[x.strip() for x in s.splitlines() if x.strip() and not x.startswith('>')]
  for line in difflib.ndiff(clean(D[(k[0],'A')]),clean(t)):
   if line.startswith(('- ','+ ')):dif.append(dict(**base,change=line[:1],parameter_line=line[2:]))
 if k in Q:
  a=Q[k]; xs=[r[0] for r in a]; assert all(y>x for x,y in zip(xs,xs[1:])); peak=max(a,key=lambda r:r[1]); raw=clip=power=0
  for x,p in spec:
   if not xs[0]<=x<=xs[-1]:continue
   i=min(bisect.bisect_right(xs,x)-1,len(xs)-2);v=a[i][1]+(a[i+1][1]-a[i][1])*(x-xs[i])/(xs[i+1]-xs[i]); f=q*p*x*1e-9/(h*c*1000);raw+=f*v;clip+=f*max(0,v);power+=p
  j=float(jv[k]['jsc']);qe.append(dict(**base,peak_pct=peak[1],peak_nm=peak[0],last_nm_QE_ge_1pct=max((r[0] for r in a if r[1]>=1),default=None),min_pct=min(r[1] for r in a),points=len(a),min_nm=xs[0],max_nm=xs[-1],covered_power=power,jsc_qe=raw,jsc_clipped=clip,jsc_jv=j,absolute_error=abs(raw-j),relative_error_pct=abs(raw-j)/abs(j)*100 if abs(j)>=1e-6 else None))
 if k in G:
  a=G[k];assert all(y[0]>=x[0] for x,y in zip(a,a[1:])),k
  vals=[integ(a,1,lo,hi) for lo,hi in zip(bounds,bounds[1:])];total=sum(vals)
  for i,(lo,hi) in enumerate(zip(bounds,bounds[1:])):
   b=dict(**base,layer=['HTL','Absorber','ETL','FTO'][i],material=names[i],lo_um=lo,hi_um=hi);gen.append(dict(**b,Jgen=vals[i],fraction_pct=100*vals[i]/total if total else None)); rr=[integ(a,col,lo,hi) for col in range(2,6)];rec.append(dict(**b,total_bulk=rr[0],SRH=rr[1],radiative=rr[2],Auger=rr[3],generation_minus_bulk=vals[i]-rr[0]))
 if k in E:
  a=E[k];
  for i,x in enumerate(bounds[1:-1]):
   left=[r for r in a if r[1]<=x+1e-7];right=[r for r in a if r[1]>=x-1e-7]; l=min(left,key=lambda r:abs(r[1]-x));r=min(reversed(right),key=lambda r:abs(r[1]-x));bands.append(dict(**base,interface=i+1,x_um=x,left_x=l[1],right_x=r[1],delta_Ec=r[3]-l[3],delta_Ev=r[6]-l[6]))
  for side,r in [('left',a[0]),('right',a[-1])]:contacts.append(dict(**base,side=side,x_um=r[1],Ec_minus_Fn=r[3]-r[4],Fp_minus_Ev=r[5]-r[6]))
 for ext,data in [('qe',Q),('gen',G),('eb',E)]:
  if k not in data:audit.append(dict(**base,type=ext,file='MISSING'))
for dev in sorted(set(k[0] for k in D)):
 a=float(jv[(dev,'A')]['jsc']);b=float(jv[(dev,'B')]['jsc']);summary.append(dict(device=dev,Jsc_A=a,Jsc_B=b,ETL_suppression_drop_pct=100*(1-b/a),ETL_generation_fraction_A=next((r['fraction_pct'] for r in gen if r['device']==dev and r['group']=='A' and r['layer']=='ETL'),None)))
for n,r in [('01_DEF_Differences.csv',dif),('02_Spectrum_Audit.csv',[dict(points=len(spec),power=sum(p for x,p in spec))]),('03_QE_Analysis.csv',qe),('06_Layer_Generation.csv',gen),('07_Layer_Recombination.csv',rec),('08_Energy_Band_Offsets.csv',bands),('09_Contact_Edge_Separations.csv',contacts),('10_Representative_Diagnosis.csv',summary),('11_Data_Quality_Audit.csv',audit)]:write(n,r)
print('DEF, QE, GEN, EB:',len(D),len(Q),len(G),len(E));print(summary)
