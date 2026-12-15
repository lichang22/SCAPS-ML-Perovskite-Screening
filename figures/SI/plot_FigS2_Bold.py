"""Reproduce Fig. S2 from archived plotted vector coordinates (not raw OOF).
Only column heading font weight changed from the consolidated revision.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent
font='Times New Roman' if any(f.name=='Times New Roman' for f in font_manager.fontManager.ttflist) else 'Liberation Serif'
plt.rcParams.update({'font.family':font,'font.size':9,'axes.labelsize':9,'axes.titlesize':9.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.7,'mathtext.fontset':'stix'})
BLUE='#4F81BD'; RED='#A64E50'
TARGETS=[r'$\mathbf{V}_{\mathbf{OC}}$ (V)',r'$\mathbf{J}_{\mathbf{SC}}$ (mA cm$^{\mathbf{-2}}$)','FF (%)','PCE (%)']
FAMS=[r'A$_3$BX$_3$',r'A$_3$BX',r'ABX$_3$','Combined']


def boxed(ax, *, categorical=False):
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color('black'); sp.set_linewidth(.8); sp.set_zorder(10)
    ax.xaxis.set_ticks_position('bottom'); ax.yaxis.set_ticks_position('left')
    ax.tick_params(axis='both',which='both',direction='in',top=False,right=False,bottom=True,left=True,labeltop=False,labelright=False,width=.75,length=3)
    ax.tick_params(which='minor',length=1.5)
    if categorical: ax.tick_params(which='minor',length=0)

def main():
    models=['LightGBM','CatBoost','CatBoost','XGBoost','CatBoost','XGBoost','CatBoost','XGBoost','CatBoost','CatBoost','CatBoost','LightGBM','LightGBM','XGBoost','LightGBM','LightGBM']
    scores=[.986,.986,.928,.984,.995,.996,.958,.994,.990,.995,.964,.997,.993,.994,.947,.991]
    data=pd.read_csv(ROOT/'data/S2_archived_vector_coordinates.csv',float_precision='round_trip')
    values=[g[['SCAPS_plot_coordinate','Prediction_plot_coordinate']].to_numpy() for _,g in data.groupby('Panel',sort=True)]
    assert len(values)==16 and sum(map(len,values))==16036
    recovered=[1-((v[:,0]-v[:,1])**2).sum()/((v[:,0]-v[:,0].mean())**2).sum() for v in values]
    assert max(abs(np.array(recovered)-scores))<.006
    fig,axs=plt.subplots(4,4,figsize=(7.2,7.6)); fig.subplots_adjust(left=.09,right=.985,bottom=.095,top=.94,wspace=.33,hspace=.55)
    bounds=[]
    for j in range(4):
        a=np.concatenate(values[j::4]); lo=min(a.min(),0); hi=a.max(); step=[.25,10,20,10][j]; lo=np.floor(lo/step)*step; hi=np.ceil(hi/step)*step; bounds.append((lo,hi))
    for i,ax in enumerate(axs.flat):
        j=i%4; a=values[i]; lo,hi=bounds[j]; ax.scatter(a[:,0],a[:,1],s=2.8,color=BLUE,alpha=.55,edgecolors='none'); ax.plot([lo,hi],[lo,hi],'--',lw=.8,color=RED)
        ax.set(xlim=(lo,hi),ylim=(lo,hi)); ax.set_aspect('equal'); ax.tick_params(length=2.2,pad=1.6); tickset=[[0,.5,1,1.5],[-10,0,20,40,60],[0,25,50,75,100],[-10,0,20,40]][j]; tickset=[t for t in tickset if lo<=t<=hi]; ax.set_xticks(tickset); ax.set_yticks(tickset); ax.set_title(f'({chr(97+i)}) {models[i]}',loc='left',pad=4,fontsize=8.5)
        ax.text(.04,.94,f'$R^2$ = {scores[i]:.3f}',transform=ax.transAxes,va='top',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=1))
        if i<4: ax.text(.5,1.26,TARGETS[j],transform=ax.transAxes,ha='center',fontsize=9.5,fontweight='bold')
        if j==0: ax.set_ylabel(FAMS[i//4],fontweight='bold')
    for ax in axs.flat: boxed(ax)
    fig.supxlabel('SCAPS-1D value (units indicated above each column)',fontsize=9,y=.025); fig.supylabel('ML-predicted value',fontsize=9,x=.012)
    for ext in ('pdf','svg','png'):
        fig.savefig(ROOT/f'FigS2_final.{ext}',dpi=1200 if ext=='png' else 300,facecolor='white')
    fig.savefig(ROOT/'FigS2_preview.png',dpi=150,facecolor='white')
    plt.close(fig)

if __name__=='__main__': main()
