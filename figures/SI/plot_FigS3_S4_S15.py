from pathlib import Path
import re, json, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent
OUT=ROOT
font='Times New Roman' if any(f.name=='Times New Roman' for f in font_manager.fontManager.ttflist) else 'Liberation Serif'
plt.rcParams.update({'font.family':font,'font.size':9,'axes.labelsize':9,'axes.titlesize':9.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.7,'mathtext.fontset':'stix'})
BLUE='#4F81BD'; TEAL='#397B73'; GOLD='#B68B4D'; RED='#A64E50'
report={}
def save(fig,n):
    for ext in ('pdf','svg','png'):
        fig.savefig(OUT/f'FigS{n}_final.{ext}',dpi=1200 if ext=='png' else 300,facecolor='white')
    fig.savefig(ROOT/f'FigS{n}_preview.png',dpi=140,facecolor='white'); plt.close(fig)

def boxed(ax, *, categorical=False):
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color('black'); sp.set_linewidth(.8); sp.set_zorder(10)
    ax.xaxis.set_ticks_position('bottom'); ax.yaxis.set_ticks_position('left')
    ax.tick_params(axis='both',which='both',direction='in',top=False,right=False,bottom=True,left=True,labeltop=False,labelright=False,width=.75,length=3)
    ax.tick_params(which='minor',length=1.5)
    if categorical: ax.tick_params(which='minor',length=0)
def feature_label(s):
    layer,part=s.split('_',1); layer={'Abs':'Absorber'}.get(layer,layer)
    sy={'Eg_eV':r'E_g','Chi_eV':r'\chi','Eps_r':r'\varepsilon_r','mu_n':r'\mu_n','mu_p':r'\mu_p','Thickness_nm':'d','log10_Nt':r'\log_{10}N_t','log10_NA':r'\log_{10}N_A','log10_ND':r'\log_{10}N_D'}[part]
    return layer+' $'+sy+'$'
def native(n):
    data=pd.read_csv(ROOT/f'data/S{n}_archived_bar_geometry.csv')
    assert len(data)==40
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.9)); fig.subplots_adjust(left=.235,right=.98,bottom=.09,top=.94,wspace=.85,hspace=.36)
    for j,ax in enumerate(axs.flat):
        q=data[data.Panel==j+1].sort_values('Rank'); vals=q.Importance_from_vector_geometry.to_numpy(); labels=q.Original_descriptor.tolist()
        ax.barh(np.arange(10),vals,color=BLUE,height=.66); ax.set_yticks(np.arange(10),[feature_label(s) for s in labels],fontsize=8.5); ax.invert_yaxis(); ax.set_xlabel('Normalized native importance'); ax.set_title(f'({chr(97+j)}) '+[r'$V_{\mathrm{OC}}$',r'$J_{\mathrm{SC}}$','FF','PCE'][j],loc='left'); ax.grid(axis='x',color='#e5e5e5',lw=.6); ax.set_axisbelow(True); ax.set_xlim(0,max(vals)*1.09); boxed(ax)
    save(fig,n)
def s15():
    inv=pd.read_csv(ROOT/'data/Profile_Inventory_152_updated.csv'); counts=inv.groupby('Layer')['Five_numeric_match_any_Batch02_06'].agg(['sum','count']); print(counts)
    order=['Abs','ETL','HTL']; good=counts.loc[order,'sum'].to_numpy(); total=counts.loc[order,'count'].to_numpy(); assert list(good)==[27,23,26] and list(total)==[79,32,41]
    fig,ax=plt.subplots(figsize=(6.6,3.1)); fig.subplots_adjust(left=.15,right=.96,bottom=.22,top=.82); yy=np.arange(3); ax.barh(yy,good,color=TEAL,label='Five-descriptor match'); ax.barh(yy,total-good,left=good,color='#D3D9DE',label='Not fully matched'); ax.set_yticks(yy,['Absorber','ETL','HTL']); ax.invert_yaxis(); ax.set_xlim(0,90); ax.set_xlabel('Number of parameter profiles'); ax.spines[['top','right']].set_visible(False); ax.set_title('Literature numerical-match coverage: 76/152 (50.0%)',loc='left',pad=13); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.23),ncol=2,frameon=False,fontsize=8.5)
    for i,(g,t) in enumerate(zip(good,total)): ax.text(g/2,i,f'{g}',ha='center',va='center',color='white',fontweight='bold'); ax.text(g+(t-g)/2,i,f'{t-g}',ha='center',va='center'); ax.text(t+1,i,f'{g/t:.1%}',va='center')
    boxed(ax); save(fig,15); report['S15']={'full_match':good.tolist(),'total':total.tolist(),'note':'Includes one preprint-only profile; no historical-origin claim.'}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--figure',choices=['3','4','15','all'],default='all'); a=p.parse_args()
    for n in (3,4,15):
        if a.figure in (str(n),'all'): s15() if n==15 else native(n)
