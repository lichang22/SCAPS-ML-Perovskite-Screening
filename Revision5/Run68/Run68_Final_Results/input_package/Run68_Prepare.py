#!/usr/bin/env python3
from pathlib import Path
import argparse, re, hashlib, csv, difflib, zipfile, shutil
p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path.cwd()); args=p.parse_args(); root=args.root.resolve()
sha=lambda b:hashlib.sha256(b).hexdigest()
src=root/'data'; out=root/'results'/'Run68_Hossain_Corrected_Package'
expected={'P0':'9a2deecca87257daf1da2be6fe5087a96ee1536f61052a71b41089b4b84d9b73','P1':'62e8d67acebbfc1815282fb18c5dd8a1f077db76d2228ccaa1b7f0c3bd9dbd0f','P2H':'0d88496e374c89d6f3be04a9943b511ccf6478d2a5fd765368c48dc4b640b079'}
old={m:(src/f'R60_EXP10_{m}.def').read_bytes() for m in expected}
for m,b in old.items(): assert sha(b)==expected[m],m
assert not out.exists(),f'Output exists: {out}; preserve or rename before rerun'
texts={m:b.decode('latin1') for m,b in old.items()}; new={}; rows=[]; diffs=[]
for m in ('P0','P1'):
 t=texts[m]; assert re.findall(r'(?m)^name : ([^\r\n]+)',t)==['CFTS','CsSnI3','PCBM','ITO']
 for iface,ns,ps in [('CFTS / CsSnI3',1e-18,1e-19),('CsSnI3 / PCBM',1e-17,1e-18)]:
  pat=r'(?ms)(^interfacename : '+re.escape(iface)+r'\r?\n)(.*?)(?=^layer\r?$)'
  def edit(match):
   block=match[2]
   assert block.count('interface recombination')==1
   for key,target in [('sigma_nleft',ns),('sigma_nright',ns),('sigma_pleft',ps),('sigma_pright',ps)]:
    def sub(x):
     before=float(x[2]); assert before==1e-23,(m,iface,key,before)
     after=target*1e-4
     rows.append([m,iface,key,before,after,before*1e4,target,'Hossain 2023 Table 2'])
     return x[1]+(x[2] if target==1e-19 else f'{after:.9e}')
    block,n=re.subn(r'(?m)^('+key+r' : )([\d.eE+-]+)',sub,block); assert n==1
   return match[1]+block
  t,n=re.subn(pat,edit,t); assert n==1,iface
 a=texts[m].splitlines(); b=t.splitlines(); assert len(a)==len(b)
 changed=[(x,y) for x,y in zip(a,b) if x!=y]; assert len(changed)==6 and all(x.startswith('sigma_') and x.split(':')[0]==y.split(':')[0] for x,y in changed)
 new[m]=t.encode('latin1'); diffs.extend(difflib.unified_diff(a,b,fromfile='old_'+m,tofile='corrected_'+m,lineterm=''))
# P0/P1 differ only in absorber radiative line; P2H exactly matches applying floors to corrected P1.
a=new['P0'].decode('latin1').splitlines(); b=new['P1'].decode('latin1').splitlines(); delta=[(x,y) for x,y in zip(a,b) if x!=y]; assert len(a)==len(b) and len(delta)==1 and delta[0][0].startswith('K_rad')
# Verify historical P2H floor and all other lines by comparison with corrected P1.
c=texts['P2H'].splitlines(); assert len(b)==len(c)
changes=[(x,y) for x,y in zip(b,c) if x!=y]; assert len(changes)==11
assert sum(x.startswith('sigma_') and float(y.split(':')[1].split()[0])==1e-19 for x,y in changes)==8
assert sum(x.startswith(('Nt(uniform)','Nleft','Nright')) and float(y.split(':')[1].split()[0])==1e22 for x,y in changes)==3
for d in ('def','script','audit','data'): (out/d).mkdir(parents=True,exist_ok=True)
for m,b in old.items(): (out/'data'/f'R60_EXP10_{m}.def').write_bytes(b)
for m,b in new.items():
 stem=f'R68_Hossain_{m}'; (out/'def'/f'{stem}.def').write_bytes(b)
 script=f'''clear simulations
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
'''
 (out/'script'/f'{stem}.script').write_bytes(script.replace('\n','\r\n').encode())
(out/'script'/'R68_Hossain_All.script').write_bytes(b'\r\n'.join((out/'script'/f'R68_Hossain_{m}.script').read_bytes() for m in new))
with (out/'audit'/'Interface_Parameter_Audit.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow(['mode','interface','field','old_m2','new_m2','old_cm2','new_cm2','source']); w.writerows(rows)
(out/'audit'/'DEF_Diff.txt').write_text('\n'.join(diffs)+'\n')
(out/'audit'/'Notes.txt').write_text('Hossain 2023 DOI 10.1039/D3RA02910G, Table 2 p23517: corrected electron/hole capture cross sections. Optimized interface densities retained: CFTS 1e10, PCBM 1e8 cm^-2 (section 3.8). Section 3.9 reports Rs 0.5 and Rsh 1e5 as fixed conditions in separate sweeps, not explicitly assigned to final Table 4 device. Main comparison retains prior no added Rs/Rsh; user must disable both in Action Panel. Historical P2H is unchanged and retained, not rerun. Defect energy 0.60 eV inherited, not specified by Table 2. Use 300 K, right illumination, AM1_5G 1 sun.spe, ND 0, 1000 W/m2, voltage applied left, consumer reference, V 0 to 1.2 step 0.01 stop after Voc. Scripts set IV scan only; verify working conditions manually. Numerical convergence not tested here. No tuning to literature efficiency.\n')
shutil.copy2(Path(__file__),out/'Run68_Prepare.py')
(out/'SHA256SUMS.txt').write_text(''.join(f'{sha(f.read_bytes())}  {f.relative_to(out).as_posix()}\n' for f in sorted(out.rglob('*')) if f.is_file()))
z=out.with_suffix('.zip')
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
 for file in sorted(out.rglob('*')):
  if file.is_file(): f.write(file,Path(out.name)/file.relative_to(out))
with zipfile.ZipFile(z) as f: assert f.testzip() is None
print('PASS: original DEF hashes 3/3; corrected P0/P1 6 changed lines each; P0-P1 1 line; retained P2H 11 lines from corrected P1')
print(z,sha(z.read_bytes()))
