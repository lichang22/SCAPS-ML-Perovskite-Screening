#!/usr/bin/env python3
"""Reproduce four independent main-text panels and the SI metric heatmaps.
Inputs are verbatim formal Run41 outputs, not smoke-test outputs. PCE only.
Usage: python plot_Fig14_Provenance.py --panel all [--dpi 1200]
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
D = HERE/'data'
SUB = ['Absorber_evidence','All_layer_matched','Conservative_matched']
SL = ['Absorber evidence','All-layer matched','Conservative']
PRO = ['random','absorber','transport_pair']
PL = ['Random','Absorber-\ngrouped','ETL/HTL-\ngrouped']
TR = ['Full_training','Evidence_filtered','Random_size_matched']
TL = ['Full training','Evidence-filtered','Size-matched']
COL = ['#466C8B','#397B73','#B68B4D']
INK='#26343E'; GRID='#E1E5E7'
font = 'Times New Roman' if any(f.name=='Times New Roman' for f in font_manager.fontManager.ttflist) else 'Liberation Serif'
plt.rcParams.update({'font.family':font,'font.size':9,'axes.labelsize':9.5,'axes.titlesize':10,'axes.titleweight':'bold','axes.edgecolor':INK,'axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.linewidth':.7,'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':3,'ytick.major.size':3,'legend.fontsize':8.1,'legend.frameon':False,'figure.facecolor':'white','axes.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix','savefig.facecolor':'white','axes.unicode_minus':True})


def boxed(ax, *, categorical=False):
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color('black'); sp.set_linewidth(.8); sp.set_zorder(10)
    ax.xaxis.set_ticks_position('bottom'); ax.yaxis.set_ticks_position('left')
    ax.tick_params(axis='both',which='both',direction='in',top=False,right=False,bottom=True,left=True,labeltop=False,labelright=False,width=.75,length=3)
    ax.tick_params(which='minor',length=1.5)
    if categorical: ax.tick_params(which='minor',length=0)

def load():
    meta=json.loads((D/'Run41_Metadata.json').read_text())
    assert meta['status']=='complete' and not meta['smoke'] and meta['summary_rows']==63
    cv=pd.read_csv(D/'Run41_Subset_Coverage.csv').set_index('Subset')
    cc=pd.read_csv(D/'Run41_Control_Comparison.csv').set_index(['Subset','Protocol','Training'])
    co=pd.read_csv(D/'Run41_Contrasts.csv').set_index(['Subset','Protocol','Metric'])
    assert len(cc)==27 and cc.index.is_unique and len(co)==45
    assert cv.loc[['Full_database']+SUB,'N'].tolist()==[10011,2592,2370,2186]
    for s in SUB:
        for p in PRO:
            assert np.isclose(co.loc[(s,p,'R2'),'Filtered_minus_random_mean'],cc.loc[(s,p,TR[1]),'R2_mean']-cc.loc[(s,p,TR[2]),'R2_mean'])
    return cv,cc,co

CV,CC,CO=load()

def canvas(letter,title,left=.17,right=.97,bottom=.18,top=.78):
    # Identical physical page sizes; no tight crop. All four panels align in LaTeX.
    fig=plt.figure(figsize=(3.55,3.05))
    ax=fig.add_axes([left,bottom,right-left,top-bottom])
    fig.text(.028,.965,f'({letter})',fontsize=11,fontweight='bold',va='top')
    fig.text(.12,.96,title,fontsize=10.4,fontweight='bold',va='top')
    return fig,ax

def clean(ax,axis='y'):
    ax.spines[['right','top']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color=GRID,linewidth=.55)

def panel_a():
    fig,ax=canvas('a','Dataset coverage',left=.39,right=.97,bottom=.18,top=.84)
    n=CV.loc[['Full_database']+SUB,'N'].to_numpy(); pct=n/n[0]*100
    y=np.arange(4)
    ax.barh(y,pct,color=['#8F9DA7','#B68B4D','#466C8B','#397B73'],height=.52)
    for i,(v,k) in enumerate(zip(pct,n)):
        # Full label fits in the bar; shorter bars use exterior labels.
        ax.text(v-3 if i==0 else v+2.2,i,f'{k:,}  ({v:.1f}%)',ha='right' if i==0 else 'left',va='center',fontsize=8.6,color='white' if i==0 else INK,fontweight='bold' if i==0 else 'normal')
    ax.set_yticks(y,['Full database','Absorber\nevidence','All-layer\nmatched','Conservative'])
    ax.set_xlim(0,103); ax.set_ylim(3.6,-.6); ax.set_xticks([0,25,50,75,100]); ax.set_xlabel('Configurations retained (%)'); clean(ax,'x'); ax.spines['left'].set_visible(False); ax.tick_params(axis='y',length=0,pad=5)
    return fig

def grouped(letter,metric,title,ylabel,ylim,ticks):
    fig,ax=canvas(letter,title,left=.15,right=.965,bottom=.20,top=.77)
    x=np.arange(3); w=.23
    for j,(t,c) in enumerate(zip(TR,COL)):
        y=[CC.loc[('All_layer_matched',p,t),metric+'_mean'] for p in PRO]
        err=[CC.loc[('All_layer_matched',p,t),metric+'_std'] for p in PRO] if j==2 else None
        ax.bar(x+(j-1)*w,y,width=w*.9,color=c,edgecolor='none',zorder=3,yerr=err,error_kw={'ecolor':INK,'elinewidth':.85,'capsize':2.2,'capthick':.85})
    # Dedicated compact two-line key above the plotting area.
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(COL,TL)],loc='upper center',bbox_to_anchor=(.55,.875),ncol=3,handlelength=1.0,handletextpad=.35,columnspacing=.85,borderaxespad=0)
    ax.set_xticks(x,PL); ax.set_ylim(*ylim); ax.set_yticks(ticks); ax.set_ylabel(ylabel); ax.set_xlim(-.5,2.5); clean(ax)
    return fig

def panel_d():
    fig,ax=canvas('d','Size-matched training contrast',left=.37,right=.95,bottom=.28,top=.82)
    vals=np.array([[CO.loc[(s,p,'R2'),'Filtered_minus_random_mean'] for p in PRO] for s in SUB]); vmax=.5
    cmap=LinearSegmentedColormap.from_list('contrast',['#A84D4D','#F8F8F6','#397B73'])
    im=ax.pcolormesh(np.arange(4)-.5,np.arange(4)-.5,vals,cmap=cmap,norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax),shading='flat',rasterized=False); ax.set_ylim(2.5,-.5)
    for i in range(3):
        for j in range(3):
            v=vals[i,j]; ax.text(j,i,f'{v:+.3f}',ha='center',va='center',fontsize=9.1,color='white' if abs(v)>.28 else INK,fontweight='bold')
    ax.set_yticks(range(3),['Absorber\nevidence','All-layer\nmatched','Conservative']); ax.set_xticks(range(3),PL); ax.tick_params(length=0,pad=4)
    for x in np.arange(-.5,3,1): ax.axvline(x,color='white',lw=1.2)
    for y in np.arange(-.5,3,1): ax.axhline(y,color='white',lw=1.2)
    for sp in ax.spines.values(): sp.set_visible(False)
    cb=fig.colorbar(im,cax=fig.add_axes([.39,.123,.50,.033]),orientation='horizontal',ticks=[-.5,0,.5]); cb.ax.tick_params(labelsize=8.5,length=2); cb.outline.set_linewidth(.45); cb.solids.set_rasterized(False)
    fig.text(.64,.025,r'$\Delta R^2$ (filtered $-$ size-matched mean)',ha='center',fontsize=8.5)
    return fig

def si_figure():
    fig=plt.figure(figsize=(7.1,6.9)); fig.subplots_adjust(left=.24,right=.975,bottom=.085,top=.91,wspace=.27,hspace=.36)
    axs=fig.subplots(2,2)
    metrics=[('R2',r'$R^2$',0,1,'#466C8B'),('RMSE','RMSE (pp)',0,10,'#A57943'),('MAE','MAE (pp)',0,8,'#A57943'),('Spearman',r'Spearman $r_s$',0,1,'#397B73')]
    labels=[f'{short} | {p}' for short in ['Abs. evidence','All-layer','Conservative'] for p in ['Random','Absorber','ETL/HTL']]
    for i,(ax,(metric,title,lo,hi,color)) in enumerate(zip(axs.ravel(),metrics)):
        arr=np.array([[CC.loc[(s,p,t),metric+'_mean'] for t in TR] for s in SUB for p in PRO]); cmap=LinearSegmentedColormap.from_list(metric,['#F6F7F7',color]); norm=Normalize(lo,hi)
        im=ax.pcolormesh(np.arange(4)-.5,np.arange(10)-.5,arr,cmap=cmap,norm=norm,shading='flat',rasterized=False); ax.set_ylim(8.5,-.5)
        for r in range(9):
            for c in range(3):
                v=arr[r,c]; ax.text(c,r,f'{v:.3f}' if metric in ('R2','Spearman') else f'{v:.2f}',ha='center',va='center',fontsize=8.7,color='white' if norm(v)>.62 else INK)
        for j in [-.5,2.5,5.5,8.5]: ax.axhline(j,color='white',lw=2.0)
        ax.set_xticks(range(3),['Full','Filtered','Size-matched']); ax.xaxis.tick_bottom(); ax.tick_params(axis='both',length=0,pad=3,labelsize=8.7)
        ax.set_yticks(range(9),labels if i%2==0 else ['']*9)
        ax.set_title(f'({chr(97+i)}) {title}',loc='left',pad=8)
        for sp in ax.spines.values(): sp.set_visible(False)
    fig.text(.5,.025,'PCE only | Each row uses identical eligible test configurations across training regimes.',ha='center',fontsize=9)
    return fig

NAMES={'a':'Fig14a_Provenance_Subset_Coverage','b':'Fig14b_PCE_Provenance_R2','c':'Fig14c_PCE_Provenance_RMSE','d':'Fig14d_Size_Matched_Contrast','si':'FigS17_Provenance_Ablation_Metrics'}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--panel',choices=['all','a','b','c','d','si'],default='all'); parser.add_argument('--dpi',type=int,default=1200); args=parser.parse_args()
    makers={'a':panel_a,'b':lambda:grouped('b','R2','PCE prediction: all-layer subset',r'Pooled OOF $R^2$',(0,1.08),np.arange(0,1.01,.2)),'c':lambda:grouped('c','RMSE','Prediction error: all-layer subset','PCE RMSE (pp)',(0,8.6),np.arange(0,9,2)),'d':panel_d,'si':si_figure}
    for key in (makers if args.panel=='all' else [args.panel]):
        fig=makers[key](); stem=HERE/NAMES[key]
        for ax in fig.axes:
            if ax.get_label() != '<colorbar>' and not hasattr(ax,'_colorbar'): boxed(ax,categorical=key in ('d','si'))
        for ext in ['pdf','svg','png']:
            fig.savefig(stem.with_suffix('.'+ext),dpi=args.dpi if ext=='png' else 300)
        fig.savefig(HERE/(NAMES[key]+'_preview.png'),dpi=170)
        plt.close(fig); print('Saved',stem.name,flush=True)
    print('Font:',font)
if __name__=='__main__': main()
