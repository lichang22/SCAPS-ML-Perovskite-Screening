#!/usr/bin/env python3
from pathlib import Path
import argparse, csv, hashlib, re, shutil, zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def sha(b): return hashlib.sha256(b).hexdigest()
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def readzip(p):
    with zipfile.ZipFile(p) as z:
        check(z.testzip() is None,str(p)+' corrupt')
        return {n:z.read(n) for n in z.namelist() if not n.endswith('/')}
def write(p,header,rows):
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)
def get(files,name):
    hits=[b for n,b in files.items() if Path(n).name==name]; check(len(hits)==1,'Missing/duplicate '+name); return hits[0]
def parse(ivb,txtb,stem,mode):
    iv=ivb.decode('latin1'); txt=txtb.decode('latin1')
    def f(k): return float(re.search(r'(?m)^'+re.escape(k)+r'\s*=\s*([-+\d.eE]+)',iv)[1])
    v=np.array([f(k) for k in ['Voc','Jsc','FF','eta']]); mpp=[f('V_MPP'),f('J_MPP')]
    rows=[]
    for l in iv.splitlines():
        t=l.split()
        if len(t)==11:
            try: rows.append([float(x) for x in t])
            except ValueError: pass
    d=np.array(rows); check(d.ndim==2 and len(d)>3 and np.isfinite(d).all(),stem+' bad grid')
    x,j=d[:,:2].T; p=-x*j
    tv=np.array([float(re.search(r'(?m)^'+k+r'\s+([-+\d.eE]+)',txt)[1]) for k in ['xvalue','yvalue','zvalue','uvalue']])
    flags=[np.all(np.diff(x)>0),abs(x[0])<1e-8,j[0]<0<j[-1],0<np.argmax(p)<len(x)-1,np.allclose(v,tv,rtol=1e-5,atol=5e-5),abs(v[0]*v[1]*v[2]/100-v[3])<.001,0<v[0]<1.3,abs(j[0]+v[1])<.001,'AM1_5G 1 sun.spe' in iv,bool(re.search(r'Temperature\s+300\.00\s+K',iv)),bool(re.search(r'Incident power on solar cell structure\s+100\.0000',iv)),'Calculation under illumination' in iv,'voltage V applied to left contact' in iv,stem+'.def' in iv,np.max(abs(d[:,9]))==0 if mode=='P0' else np.max(abs(d[:,9]))>0,np.max(abs(np.diff(x)-.01))<1e-5,abs(mpp[0]*mpp[1]-v[3])<.001]
    check(all(flags),f'{stem}: audit failed {flags}')
    return v,d,[stem,len(d),x[0],x[-1],*map(int,flags),'PASS'],mpp

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path.cwd()); a=ap.parse_args(); root=a.root.resolve(); res=root/'results'
    raw=res/'R68.zip'; old=res/'Run68_Original_Inputs.zip'; pkg=res/'Run68_Hossain_Corrected_Package.zip'; out=res/'Run68_Final_Results'
    check(not out.exists() and not out.with_suffix('.zip').exists(),'Output exists; preserve or rename before rerunning')
    check(sha(raw.read_bytes())=='7d807c088209135a665ae4fd3203eb0d36461ea65c65cda4ad82fdc4e5a7ec82','Raw ZIP hash differs from server record')
    rf,of,pf=map(readzip,[raw,old,pkg]); pref='Run68_Hossain_Corrected_Package/'
    for line in pf[pref+'SHA256SUMS.txt'].decode().splitlines():
        digest,n=line.split('  ',1); check(sha(pf[pref+n])==digest,'Input package hash '+n)
    for line in of['audit/Original_DEF_SHA256.txt'].decode().splitlines():
        digest,n=line.split(None,1); name=Path(n).name; check(sha(of['data/'+name])==digest,'Historical DEF hash '+name)
    for line in of['data/Original_Audit/EXP10_Results_SHA256.txt'].decode().splitlines():
        digest,n=line.split(None,1); check(sha(of['data/Original_Results/'+Path(n).name])==digest,'Historical result hash '+n)
    modes=['P0','P1','P2H']; originals={m:of['data/R60_EXP10_'+m+'.def'] for m in modes}
    for m,b in originals.items(): check(pf[pref+'data/R60_EXP10_'+m+'.def']==b,'Historical DEF mismatch '+m)
    news={m:pf[pref+'def/R68_Hossain_'+m+'.def'] for m in modes[:2]}
    def diff(a,b):
        a=a.decode('latin1').splitlines(); b=b.decode('latin1').splitlines(); check(len(a)==len(b),'DEF line counts'); return [(x,y) for x,y in zip(a,b) if x!=y]
    for m in modes[:2]:
        ds=diff(originals[m],news[m]); check(len(ds)==6 and all(x.startswith('sigma_') for x,y in ds),'Unexpected changes '+m)
        for iface,ns,ps in [('CFTS / CsSnI3',1e-22,1e-23),('CsSnI3 / PCBM',1e-21,1e-22)]:
            block=re.search(r'(?ms)^interfacename : '+re.escape(iface)+r'\r?\n(.*?)(?=^layer\r?$)',news[m].decode('latin1'))[1]
            for key,val in [('sigma_nleft',ns),('sigma_nright',ns),('sigma_pleft',ps),('sigma_pright',ps)]: check(np.isclose(float(re.search(r'(?m)^'+key+r' :\s*([-+\d.eE]+)',block)[1]),val,rtol=1e-10,atol=0),'Interface mismatch')
    ds=diff(news['P0'],news['P1']); check(len(ds)==1 and ds[0][0].startswith('K_rad'),'P0/P1 mismatch')
    ds=diff(news['P1'],originals['P2H']); check(len(ds)==11,'P2H diff count'); check(sum(x.startswith('sigma_') and float(y.split(':')[1].split()[0])==1e-19 for x,y in ds)==8,'P2H interface floors'); check(sum(x.startswith(('Nt(uniform)','Nleft','Nright')) and float(y.split(':')[1].split()[0])==1e22 for x,y in ds)==3,'P2H bulk floor')
    historical=[]; current=[]; audits=[]; curves=[]; mpps=[]
    for m in modes:
        stem='R60_EXP10_'+m; v,d,au,mp=parse(of['data/Original_Results/'+stem+'.iv'],of['data/Original_Results/'+stem+'.txt'],stem,m); historical.append(v); audits.append(au)
        if m=='P2H': current.append(v); curves.append(d); mpps.append(mp)
        else:
            stem='R68_Hossain_'+m; v,d,au,mp=parse(get(rf,stem+'.iv'),get(rf,stem+'.txt'),stem,m); current.append(v); curves.append(d); mpps.append(mp); audits.append(au)
    hist=np.array(historical); vals=np.array(current); ref=np.array([.872,33.99,83.46,24.73]); err=abs(vals-ref)/ref*100; olderr=abs(hist-ref)/ref*100
    for sub in ['data','audit','figures','raw','input_package','historical_inputs','scripts']: (out/sub).mkdir(parents=True)
    for p in [raw,old,pkg]: shutil.copy2(p,out/'raw'/p.name)
    for n,b in rf.items(): (out/'raw'/Path(n).name).write_bytes(b)
    for files,folder,strip in [(pf,'input_package',pref),(of,'historical_inputs','')]:
        for n,b in files.items():
            p=out/folder/n.removeprefix(strip); p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b)
    shutil.copy2(__file__,out/'scripts'/Path(__file__).name)
    headers=['Mode','Voc_V','Jsc_mA_cm2','FF_pct','PCE_pct']
    write(out/'data/Literature_Comparison.csv',headers,[['Hossain2023_simulation',*ref],*[[m,*v] for m,v in zip(modes,vals)]])
    write(out/'data/Before_After.csv',['Mode',*['Old_'+x for x in headers[1:]],*['New_'+x for x in headers[1:]],'Delta_PCE_pp'],[[m,*h,*v,v[3]-h[3]] for m,h,v in zip(modes,hist,vals)])
    write(out/'data/Relative_Error.csv',['Mode','Voc_RE_pct','Jsc_RE_pct','FF_RE_pct','PCE_RE_pct','Mean_RE_pct','Old_Mean_RE_pct'],[[m,*e,e.mean(),o.mean()] for m,e,o in zip(modes,err,olderr)])
    write(out/'data/Protocol_Contrasts.csv',['Contrast','Delta_Voc_V','Delta_Jsc_mA_cm2','Delta_FF_pp','Delta_PCE_pp'],[[f'{modes[j]} minus {modes[i]}',*(vals[j]-vals[i])] for i,j in [(0,1),(1,2),(0,2)]])
    write(out/'audit/Numerical_Audit.csv',['Source','N','Vmin','Vmax','Monotonic_V','Zero_V','Jzero_bracket','MPP_interior','TXT_agree','PCE_identity','Voc_lt_Eg','Jsc_grid','Spectrum','Temperature','Power','Light','Polarity','DEF_name','Radiative_check','Step_001','MPP_identity','Status'],audits)
    cols=['V','J','Total_rec','Total_gen','Bulk','Interface','Left_contact','Right_contact','SRH','Radiative','Auger']; rec=np.array([d[0,2:] for d in curves]); write(out/'data/Short_Circuit_Recombination.csv',['Mode',*cols[2:],'Interface_share_pct'],[[m,*r,100*r[3]/r[0]] for m,r in zip(modes,rec)])
    for m,d,mp in zip(modes,curves,mpps): write(out/'data'/f'{m}_JV.csv',cols,d)
    write(out/'data/MPP.csv',['Mode','VMPP_V','JMPP_mA_cm2'],[[m,*mp] for m,mp in zip(modes,mpps)])
    plt.rcParams.update({'font.family':'Liberation Serif','font.size':11,'axes.linewidth':.8,'pdf.fonttype':42,'svg.fonttype':'none'})
    labels=['P0','P1','P2-H']; colors=['#4C78A8','#D6A052','#398E85']
    def panel(ax,k):
        if k in [0,1]:
            for l,d,c in zip(labels,curves,colors): ax.plot(d[:,0],-d[:,1] if k==0 else -d[:,0]*d[:,1],label=l,color=c,lw=1.7)
            if k==0: ax.scatter([0,ref[0]],[ref[1],0],marker='D',facecolors='none',edgecolors='black',label='Hossain: reported endpoints',zorder=5)
            else: ax.axhline(ref[3],color='.4',ls='--',lw=.9,label='Reported maximum power')
            ax.set(xlabel='Voltage (V)',ylabel='Current density (mA cm$^{-2}$)' if k==0 else 'Power density (mW cm$^{-2}$)',xlim=(0,1.08)); ax.axhline(0,color='.6',lw=.6); ax.legend(frameon=False,fontsize=8)
        elif k==2:
            x=np.arange(4)
            for i,(l,c) in enumerate(zip(labels,colors)): ax.bar(x+(i-1)*.24,err[i],.23,label=l,color=c)
            ax.set_xticks(x,['$V_{OC}$','$J_{SC}$','FF','PCE']); ax.set_ylabel('Absolute relative error (%)'); ax.legend(frameon=False,fontsize=9)
        else:
            bot=np.zeros(3)
            for idx,l,c in [(2,'Bulk','#4C78A8'),(3,'Interface','#D6A052'),(4,'Left contact','#B7A7C7'),(5,'Right contact','#398E85')]: ax.bar(labels,rec[:,idx],bottom=bot,label=l,color=c); bot+=rec[:,idx]
            ax.set_ylabel('Recombination at 0 V (mA cm$^{-2}$)'); ax.legend(frameon=False,fontsize=8)
        ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
    def save(fig,name):
        fig.tight_layout()
        for ext in ['pdf','svg','png']: fig.savefig(out/'figures'/f'{name}.{ext}',dpi=1200 if ext=='png' else 150,bbox_inches='tight')
        plt.close(fig)
    for k in range(4):
        fig,ax=plt.subplots(figsize=(4.6,3.5)); panel(ax,k); save(fig,'Fig_EXP10'+chr(97+k))
    fig,axes=plt.subplots(2,2,figsize=(9.2,7))
    for k,ax in enumerate(axes.flat): panel(ax,k); ax.text(-.12,1.03,'('+chr(97+k)+')',transform=ax.transAxes,fontweight='bold')
    save(fig,'Fig_EXP10')
    (out/'README.txt').write_text('Hossain 2023 (DOI 10.1039/D3RA02910G): published NUMERICAL benchmark, not experimental. Corrected P0/P1 are Run68; P2H is retained Run60 historical output. Input archive hashes, historical output hashes, interface corrections and P2H floor differences verified. No extra Rs/Rsh assumed for consistency; paper reports fixed values in separate sweeps but does not explicitly assign both to final device. Actual Windows DEF bytes and resistor flags not independently verified from IV headers; recorded user Action Panel shows both off. Reference endpoints and maximum power only, no fabricated literature curves. All error metrics descriptive, not independent evidence of general accuracy. Original P0/P1 results kept for provenance, not mixed into corrected comparison.\nRaw SHA256: '+sha(raw.read_bytes())+'\n')
    (out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p.read_bytes())}  {p.relative_to(out).as_posix()}\n' for p in sorted(out.rglob('*')) if p.is_file()))
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file(): z.write(p,out.name+'/'+p.relative_to(out).as_posix())
    with zipfile.ZipFile(out.with_suffix('.zip')) as z: check(z.testzip() is None,'Final ZIP error')
    print('PASS: corrected P0/P1 and retained P2H; historical raw hashes and DEF audit'); print(vals); print('Mean errors:',err.mean(axis=1)); print('Archive:',out.with_suffix('.zip')); print('SHA256:',sha(out.with_suffix('.zip').read_bytes()))
if __name__=='__main__': main()
