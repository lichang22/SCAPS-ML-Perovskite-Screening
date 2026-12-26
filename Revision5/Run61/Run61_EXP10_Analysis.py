import argparse,csv,re,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--input',default='Run60/EXP10/results');p.add_argument('--output',default='Run61');p.add_argument('--sq',type=float,default=None);a=p.parse_args();out=Path(a.output)
for d in ['results','figures']: (out/d).mkdir(parents=True,exist_ok=True)
source=Path(a.input)
def read(name):
    if source.is_file():
        with zipfile.ZipFile(source) as z: return z.read('R60/'+name).decode('latin1')
    return (source/name).read_bytes().decode('latin1')
def save(name,rows):
    with (out/'results'/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
modes=['P0','P1','P2H']; colors=['#D6A052','#398E85','#4C78A8']; labels=['P0','P1','P2-H']; ref=np.array([.872,33.99,83.46,24.73]); keys=['Voc','Jsc','FF','PCE']; perf=[]; audit=[]; comp=[]; rec=[]; curves=[]
for m in modes:
    s=read('R60_EXP10_'+m+'.iv'); t=read('R60_EXP10_'+m+'.txt'); data=[]
    for line in s.splitlines():
        try: x=[float(v) for v in line.split()]
        except ValueError: continue
        if len(x)==11: data.append(x)
    d=np.array(data); v,j=d[:,:2].T; power=-v*j; k=int(power.argmax()); vals=np.array([float(re.search(r'^'+key+r'\s*=\s*([\d.eE+-]+)',s,re.M).group(1)) for key in ['Voc','Jsc','FF','eta']]); tv=np.array([float(re.search(r'^'+key+r'\s+([\d.eE+-]+)',t,re.M).group(1)) for key in ['xvalue','yvalue','zvalue','uvalue']]); bracket=bool(np.any((j[:-1]<=0)&(j[1:]>=0))); inside=0<k<len(v)-1; agree=bool(np.allclose(vals,tv,rtol=1e-5,atol=1e-4)); delta=abs(power[k]-vals[3]); consistency=abs(vals[0]*vals[1]*vals[2]/100-vals[3]); passed=bracket and inside and agree and delta<.05 and consistency<.01 and bool(np.all(np.diff(v)>0)) and abs(v[0])<1e-8 and abs(-j[0]-vals[1])<.001
    perf.append(dict(mode=m,**dict(zip(keys,vals))));audit.append(dict(mode=m,points=len(v),last_V=v[-1],last_J=j[-1],J0_bracketed=bracket,MPP_inside_grid=inside,IV_TXT_agree=agree,grid_PCE=power[k],grid_PCE_delta=delta,identity_delta=consistency,numerical_pass=passed,Voc_below_Eg=vals[0]<1.3,SQ_reference=a.sq,SQ_pass='pending' if a.sq is None else vals[3]<=a.sq));comp.append(dict(mode=m,**dict(zip(keys,100*abs(vals-ref)/ref)),mean_error=np.mean(100*abs(vals-ref)/ref)));rec.append(dict(mode=m,total=d[0,2],bulk=d[0,4],interface=d[0,5],contacts=d[0,6]+d[0,7],SRH=d[0,8],radiative=d[0,9],Auger=d[0,10]));curves.append(d)
for name,rows in [('Device_Performance',perf),('Numerical_Audit',audit),('Literature_Comparison',comp),('Recombination_Analysis',rec)]: save('Run61_'+name+'.csv',rows)
save('Run61_Protocol_Contrasts.csv',[dict(contrast=modes[b]+'-'+modes[c],**{k:perf[b][k]-perf[c][k] for k in keys}) for c,b in [(0,1),(1,2),(0,2)]])
plt.rcParams.update({'font.family':'Liberation Serif','mathtext.fontset':'stix','font.size':11,'axes.linewidth':.8,'svg.fonttype':'none','pdf.fonttype':42})
def draw(ax,i):
    if i in [0,1]:
        for d,c,l in zip(curves,colors,labels): ax.plot(d[:,0],-d[:,1]*(d[:,0] if i else 1),color=c,label=l,lw=1.6)
        ax.axhline(0,color='0.5',lw=.6);ax.set(xlabel='Voltage (V)',ylabel=['Current density (mA cm$^{-2}$)','Power density (mW cm$^{-2}$)'][i]);ax.legend(frameon=False)
    elif i==2:
        x=np.arange(4)
        for n,(r,c,l) in enumerate(zip(comp,colors,labels)):ax.bar(x+(n-1)*.24,[r[k] for k in keys],.23,color=c,label=l)
        ax.set_xticks(x,keys);ax.set_ylabel('Absolute relative deviation (%)');ax.legend(frameon=False)
    else:
        bottom=np.zeros(3)
        for k,c in [('bulk','#9299A3'),('interface','#4C78A8'),('contacts','#D6A052')]:
            y=np.array([r[k] for r in rec]);ax.bar(labels,y,bottom=bottom,color=c,label=k.capitalize(),width=.58);bottom+=y
        ax.set_ylabel('Recombination at short circuit (mA cm$^{-2}$)');ax.legend(frameon=False)
    ax.set_axisbelow(True);ax.grid(axis='y',color='.9',lw=.5);ax.text(.02,.98,'('+chr(97+i)+')',transform=ax.transAxes,va='top',fontweight='bold')
def export(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(out/'figures'/f'{name}.{ext}',dpi=1200 if ext=='png' else 300,bbox_inches='tight')
    plt.close(fig)
for i in range(4):
    f,ax=plt.subplots(figsize=(4.2,3.3));draw(ax,i);export(f,'Fig_EXP10'+chr(97+i))
f,axs=plt.subplots(2,2,figsize=(8.4,6.6),layout='constrained')
for i,ax in enumerate(axs.flat):draw(ax,i)
export(f,'Fig_EXP10');print(*audit,sep='\n')
