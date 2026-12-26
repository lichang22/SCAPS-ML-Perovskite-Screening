#!/usr/bin/env python3
import csv, hashlib, re, zipfile, shutil, math, argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def write(p, rows):
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerows(rows)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path('.')); ap.add_argument('--raw',type=Path); ap.add_argument('--package',type=Path); ap.add_argument('--preview',action='store_true',help='Raw-data-only local preview, not final archive'); a=ap.parse_args()
    root=a.root.resolve(); raw=a.raw or root/'results/Run67_V2_Ye2021_Raw_Results.zip'; pkg=a.package or root/'results/Run67_V2_Ye2021_Package'; out=root/'results'/('Run67_V2_Preview' if a.preview else 'Run67_V2_Final_Results')
    require(not out.exists(),f'Output exists: {out}; preserve it and use a fresh root or rename it')
    modes=['P0','P1','P2H']; exp=np.array([.64,21.81,72.1,10.1]); vals=[]; audits=[]; curves=[]; rec=[]; failed=[]
    with zipfile.ZipFile(raw) as z:
        require(z.testzip() is None,'Raw ZIP corrupt'); files={}
        for n in z.namelist():
            if n.endswith('/'): continue
            k=Path(n).name; require(k not in files,'Duplicate basename '+k); files[k]=z.read(n)
        for m in modes:
            stem='R67_V2_Ye2021_'+m; iv=files[stem+'.iv'].decode('latin1'); txt=files[stem+'.txt'].decode('latin1'); old='R67_Ye2021_'+m
            def footer(k): return float(re.search(r'(?m)^'+re.escape(k)+r'\s*=\s*([-+\d.eE]+)',iv)[1])
            v=np.array([footer(k) for k in ['Voc','Jsc','FF','eta']]); vals.append(v)
            rows=[]
            for line in iv.splitlines():
                t=line.split()
                if len(t)==11:
                    try: rows.append([float(x) for x in t])
                    except ValueError: pass
            d=np.array(rows); require(d.ndim==2 and len(d)>3 and np.isfinite(d).all(),stem+' invalid grid'); x,j=d[:,0],d[:,1]; power=-x*j
            tv=np.array([float(re.search(r'(?m)^'+k+r'\s+([-+\d.eE]+)',txt)[1]) for k in ['xvalue','yvalue','zvalue','uvalue']]); j0=np.interp(0,x,j); r0=np.array([np.interp(0,x,d[:,i]) for i in range(2,11)]); rec.append(r0)
            flags=[np.all(np.diff(x)>0),x[0]<=0<=x[-1],j.min()<0<j.max(),0<np.argmax(power)<len(x)-1, np.allclose(v,tv,rtol=1e-5,atol=5e-5),abs(v[0]*v[1]*v[2]/100-v[3])<.001,0<v[0]<1.31,abs(j0+v[1])<.03, 'AM1_5G 1 sun.spe' in iv, bool(re.search(r'Temperature\s+300\.00\s+K',iv)),bool(re.search(r'Incident power on solar cell structure\s+100\.0000',iv)), 'Calculation under illumination' in iv, 'voltage V applied to right contact' in iv,stem+'.def' in iv, (np.max(abs(d[:,9]))==0 if m=='P0' else np.max(abs(d[:,9]))>0)]
            require(all(flags),f'{m} audit failed: {flags}'); audits.append([m,len(d),x[0],x[-1],*map(int,flags), 'PASS']); curves.append(d)
            if old+'.iv' in files:
                oldiv=files[old+'.iv'].decode('latin1'); require(not re.search(r'(?m)^Voc\s*=',oldiv),'Unexpected old valid result'); failed.append([old,'No valid IV footer','Unevaluated; excluded, not zero'])
    if not a.preview:
        require(pkg.is_dir(),'Missing formal generated DEF package')
        for line in (pkg/'SHA256SUMS.txt').read_text().splitlines():
            digest,name=line.split('  ',1); require(sha(pkg/name)==digest,'Package hash mismatch: '+name)
        require(sha(pkg/'data/R67_V2_Reference_P0.def')=='31ca8e8c4db3f04d3ce43404b7de8519d2d88195f2d6c19fce8ce79a37dff609','Frozen template mismatch')
        texts=[(pkg/'def'/('R67_V2_Ye2021_'+m+'.def')).read_bytes() for m in modes]; require(texts[0]==(pkg/'data/R67_V2_Reference_P0.def').read_bytes(),'P0 changed')
        for l,r,n in [(texts[0],texts[1],1),(texts[1],texts[2],11)]:
            ll=l.splitlines(); rr=r.splitlines(); require(len(ll)==len(rr) and sum(x!=y for x,y in zip(ll,rr))==n,'DEF difference mismatch')
    for sub in ['data','audit','figures','raw','scripts']: (out/sub).mkdir(parents=True)
    shutil.copy2(raw,out/'raw'/raw.name); shutil.copy2(__file__,out/'scripts'/Path(__file__).name)
    if not a.preview: shutil.copytree(pkg,out/'input_package')
    for k,b in files.items(): (out/'raw'/k).write_bytes(b)
    vals=np.array(vals); err=abs(vals-exp)/exp*100
    write(out/'data/Experimental_Comparison.csv',[['Mode','Voc_V','Jsc_mA_cm2','FF_pct','PCE_pct'],['Ye2021',*exp],*[[m,*v] for m,v in zip(modes,vals)]])
    write(out/'data/Relative_Error.csv',[['Mode','Voc_RE_pct','Jsc_RE_pct','FF_RE_pct','PCE_RE_pct','Mean_RE_pct'],*[[m,*v,v.mean()] for m,v in zip(modes,err)]])
    write(out/'audit/Numerical_Audit.csv',[['Mode','N','Vmin','Vmax','Monotonic_V','Zero_V_covered','Jzero_bracket','MPP_interior','TXT_agree','PCE_identity','Voc_lt_Eg','Jsc_grid','Spectrum','Temperature','Power','Light','Polarity','DEF_name','Radiative_check','Status'],*audits])
    write(out/'audit/Failed_Attempts.csv',[['Mode','Evidence','Treatment'],*failed]); write(out/'data/Short_Circuit_Recombination.csv',[['Mode','Total_rec','Total_gen','Bulk','Interface','Left_contact','Right_contact','SRH','Radiative','Auger'],*[[m,*r] for m,r in zip(modes,rec)]])
    for m,d in zip(modes,curves): write(out/'data'/f'{m}_JV.csv',[['V','J','Total_rec','Total_gen','Bulk','Interface','Left_contact','Right_contact','SRH','Radiative','Auger'],*d])
    plt.rcParams.update({'font.family':'Liberation Serif','font.size':11,'axes.linewidth':.8,'pdf.fonttype':42,'svg.fonttype':'none'}); colors=['#4C78A8','#D6A052','#398E85']; labels=['P0','P1','P2-H']
    def save(fig,name):
        fig.tight_layout()
        for ext in ['pdf','svg','png']: fig.savefig(out/'figures'/f'{name}.{ext}',dpi=1200 if ext=='png' else 150,bbox_inches='tight')
        plt.close(fig)
    for power in [False,True]:
        fig,ax=plt.subplots(figsize=(4.5,3.4))
        for m,d,c in zip(labels,curves,colors): ax.plot(d[:,0],-d[:,0]*d[:,1] if power else -d[:,1],label=m,color=c,lw=1.6)
        if not power: ax.scatter([0,.64],[21.81,0],marker='D',facecolors='none',edgecolors='black',label='Ye: measured endpoints',zorder=5)
        ax.set(xlabel='Voltage (V)',ylabel='Power density (mW cm$^{-2}$)' if power else 'Current density (mA cm$^{-2}$)',xlim=(0,1.02)); ax.axhline(0,color='.6',lw=.6); ax.legend(frameon=False,fontsize=9); save(fig,'Fig_Ye_PV' if power else 'Fig_Ye_JV')
    fig,ax=plt.subplots(figsize=(5,3.4)); x=np.arange(4)
    for i,(m,c) in enumerate(zip(labels,colors)): ax.bar(x+(i-1)*.24,err[i],.23,label=m,color=c)
    ax.set_xticks(x,['$V_{OC}$','$J_{SC}$','FF','PCE']); ax.set_ylabel('Absolute relative error (%)'); ax.legend(frameon=False); save(fig,'Fig_Ye_Error')
    fig,ax=plt.subplots(figsize=(5,3.4)); r=np.array(rec); bottom=np.zeros(3)
    for idx,label,c in [(2,'Bulk','#4C78A8'),(3,'Interface','#D6A052'),(4,'Left contact','#B7A7C7'),(5,'Right contact','#398E85')]: ax.bar(labels,r[:,idx],bottom=bottom,label=label,color=c); bottom+=r[:,idx]
    ax.set_ylabel('Recombination current at 0 V (mA cm$^{-2}$)'); ax.legend(frameon=False,fontsize=9); save(fig,'Fig_Ye_Recombination')
    (out/'README.txt').write_text('Raw SHA256: '+sha(raw)+'\n'+('PREVIEW ONLY; formal input package not verified.\n' if a.preview else 'Formal input package hashes and DEF difference counts verified. Actual Windows DEF bytes not independently verified.\n')+'Ye 2021 measured endpoints only; no measured full JV curve reconstructed. Four explicit layers; ITO effective boundary 4.70 eV; failed five-layer runs unevaluated. Thicknesses from Prabhu Table 1, not Ye measured thickness. Absorber 300 nm proxy; SEM thickness unresolved. Mean SCLC trap density mapped to single SRH defect; ETL reference below lowest EC assumed. Rs/Rsh and reflectance from calibrated supplementary model, not independently measured on Ye. Error statistics descriptive for one device, no generalization. Recombination interpolated at external V=0, not internal zero bias. PCE and metrics from IV footer.\n')
    (out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in sorted(out.rglob('*')) if p.is_file()))
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file(): z.write(p,out.name+'/'+p.relative_to(out).as_posix())
    with zipfile.ZipFile(out.with_suffix('.zip')) as z: require(z.testzip() is None,'Archive failure')
    print('PASS: raw numerical audit 3/3'); print(vals); print('Mean errors:',err.mean(axis=1)); print('Archive:',out.with_suffix('.zip')); print('SHA256:',sha(out.with_suffix('.zip')))
if __name__=='__main__': main()
