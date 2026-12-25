import argparse, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
p=argparse.ArgumentParser(); p.add_argument('--data',default='Revision4_Run58_59_Inputs.zip'); p.add_argument('--out',default='Run58_Figures'); a=p.parse_args()
out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
def read(n):
    if Path(a.data).is_dir(): return pd.read_csv(Path(a.data)/n)
    with zipfile.ZipFile(a.data) as z: return pd.read_csv(z.open(n))
ml=read('Run54_Historical_ML25.csv'); rnd=read('Run57_Device_audit40.csv'); st=read('Run58_Statistics.csv'); ct=read('Run58_Contrasts.csv').set_index('mode')
assert ml.Candidate_ID.is_unique and not rnd.duplicated(['mode','Candidate_ID']).any()
assert rnd.accepted_PCE.notna().equals(rnd.numerical_pass & rnd.physical_pass)
blue='#4C78A8'; purple='#B7A7C7'; teal='#398E85'; gold='#D6A052'; gray='#9299A3'
plt.rcParams.update({'font.family':'Liberation Serif','mathtext.fontset':'stix','font.size':10,'axes.labelweight':'bold','axes.titleweight':'bold','axes.linewidth':0.85,'xtick.direction':'in','ytick.direction':'in','xtick.major.size':3,'ytick.major.size':3,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white'})
def vals(mode): return [ml[mode+'_PCE'].dropna().to_numpy(),rnd.loc[rnd['mode']==mode,'accepted_PCE'].dropna().to_numpy()]
for mode in ['P1','P2H']:
    for group,v in zip(['ML25','Random20'],vals(mode)):
        s=st[(st['mode']==mode)&(st.group==group)].iloc[0]; assert len(v)==s.n and np.isclose(v.mean(),s['mean']) and np.isclose(np.std(v,ddof=1),s.sd)
def style(ax,letter,title):
    ax.set_title(title,pad=9,fontsize=11); ax.text(-.15,1.08,f'({letter})',transform=ax.transAxes,fontweight='bold',fontsize=12,va='bottom'); ax.set_axisbelow(True); ax.grid(axis='y',color='#D6D6D6',linewidth=.55)
def distribution(ax,mode,letter):
    v=vals(mode); style(ax,letter,('P1' if mode=='P1' else 'P2-H')+' efficiency distribution')
    b=ax.boxplot(v,positions=[1,2],widths=.42,patch_artist=True,showfliers=False,medianprops={'color':'#333333','linewidth':1},whiskerprops={'color':'#555555'},capprops={'color':'#555555'})
    rng=np.random.default_rng(42)
    for i,(x,c) in enumerate(zip(v,[blue,purple]),1):
        b['boxes'][i-1].set(facecolor=c,alpha=.35,edgecolor=c); ax.scatter(i+rng.uniform(-.13,.13,len(x)),x,s=19,c=c,edgecolors='white',linewidths=.35,alpha=.9,zorder=3); ax.scatter(i,x.mean(),marker='D',s=32,facecolor='white',edgecolor='#333333',linewidth=.8,zorder=4)
    ax.set_xticks([1,2],[f'ML-selected\n({len(v[0])}/25)',f'Matched random\n({len(v[1])}/20)']); ax.set_ylim(0,35); ax.set_ylabel('SCAPS PCE (%)'); ax.legend(handles=[Line2D([],[],marker='D',markerfacecolor='white',markeredgecolor='#333333',linestyle='none',label='Mean',markersize=5)],loc='lower left',frameon=False,fontsize=9)
def forest(ax):
    style(ax,'c','Bootstrap contrasts'); ax.grid(False); ax.axvline(0,color=gray,ls='--',lw=.8)
    for mode,ys in [('P1',[3,2]),('P2H',[1,0])]:
        r=ct.loc[mode]; x=r.difference
        for y,lo,hi,c,m in [(ys[0],r.CI_low,r.CI_high,blue,'o'),(ys[1],r.cluster_low,r.cluster_high,teal,'s')]:
            ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt=m,color=c,capsize=3,markersize=5,lw=1.3)
    ax.set_yticks([2.5,.5],['P1','P2-H']); ax.set_ylim(-.65,4.2); ax.set_xlim(0,24); ax.set_xlabel('Mean PCE difference (pp)'); ax.legend(handles=[Line2D([],[],color=blue,marker='o',label='Device bootstrap'),Line2D([],[],color=teal,marker='s',label='Absorber bootstrap')],loc='upper left',frameon=False,fontsize=8,ncol=1)
def sensitivity(ax):
    style(ax,'d','Missing-result sensitivity'); x=np.arange(3); cols=['difference','difference_if_missing_zero','difference_if_missing_SQ']
    for i,(mode,c) in enumerate([('P1',blue),('P2H',teal)]):
        bars=ax.bar(x+(i-.5)*.34,ct.loc[mode,cols].astype(float),.34,color=c,label='P1' if i==0 else 'P2-H'); ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
    ax.set_xticks(x,['Accepted\nonly','Missing\n= 0','Missing\n= SQ']); ax.set_ylim(0,24); ax.set_ylabel('Mean PCE difference (pp)'); ax.legend(frameon=False,loc='upper right',ncol=2,fontsize=9)
def save(fig,name):
    for ext in ['png','svg','pdf']: fig.savefig(out/f'{name}.{ext}',dpi=1200,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
funcs=[lambda ax:distribution(ax,'P1','a'),lambda ax:distribution(ax,'P2H','b'),forest,sensitivity]
fig,axs=plt.subplots(2,2,figsize=(7.4,6.0)); fig.subplots_adjust(left=.12,right=.97,bottom=.12,top=.92,wspace=.42,hspace=.65)
for f,ax in zip(funcs,axs.flat): f(ax)
save(fig,'Fig11')
for letter,f in zip('abcd',funcs):
    fig,ax=plt.subplots(figsize=(3.65,2.85)); fig.subplots_adjust(left=.19,right=.97,bottom=.23,top=.86); f(ax); save(fig,'Fig11'+letter)
# Paired comparison uses only devices with both accepted results.
r=rnd.pivot(index='Candidate_ID',columns='mode',values='accepted_PCE').dropna(); m=ml.set_index('Candidate_ID')[['P1_PCE','P2H_PCE']].rename(columns={'P1_PCE':'P1','P2H_PCE':'P2H'}).dropna()
rows=[]; fig,ax=plt.subplots(figsize=(3.65,3.35)); fig.subplots_adjust(left=.18,bottom=.16,right=.96,top=.88); ax.set_title('Paired efficiency change',fontsize=11); ax.plot([0,35],[0,35],ls='--',color=gray,lw=.9)
for label,d,c in [('ML-selected',m,blue),('Matched random',r,purple)]:
    delta=d.P2H-d.P1; rows.append({'group':label,'n':len(d),'mean_P1':d.P1.mean(),'mean_P2H':d.P2H.mean(),'mean_change_pp':delta.mean(),'median_change_pp':delta.median(),'sd_change_pp':delta.std()}); ax.scatter(d.P1,d.P2H,s=24,color=c,edgecolor='white',linewidth=.4,label=f'{label} (n={len(d)})')
ax.set(xlim=(0,35),ylim=(0,35),xlabel='P1 PCE (%)',ylabel='P2-H PCE (%)'); ax.set_aspect('equal'); ax.grid(color='#D6D6D6',lw=.55); ax.set_axisbelow(True); ax.legend(frameon=False,fontsize=8,loc='upper left'); save(fig,'FigS_Paired'); pd.DataFrame(rows).to_csv(out/'Run58_Paired_Statistics.csv',index=False)
