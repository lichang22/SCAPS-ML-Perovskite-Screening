# -*- coding: utf-8 -*-
"""Run36.3 standalone figure. Embedded actual data; NumPy and Matplotlib only.
Run from any directory; outputs to figures/ beside codes/ if present, otherwise beside script.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
DPI=1200
SHOW=False  # Change to True to display interactively.
COLORS=['#4C78A8','#9299A3','#D6A052','#398E85','#B7A7C7','#A77D66']
GROUPS=['R24','Original','P0','P1','Random','Rule']
MODELS=GROUPS[:4]

DATA=[[31.3209, 30.4118, 31.9866, 32.096, 31.1817, 31.3971, 25.6949, 31.4114, 31.5726], [30.7115, 32.039, 31.2302, 30.6419, 6.8105, 21.8577, 31.9866], [30.7595, 30.9029, 31.8305, 31.4114, 32.039, 31.9866, 31.8094, 31.1175], [21.8577, 31.9866, 31.2302, 30.6419, 31.626, 28.0217, 22.3657, 27.5417, 30.1476], [11.0173, 0.5143, 22.3787, 0.0374, 21.4734, 15.3509, 11.9065], [24.8132, 14.2516, 4.0349, 20.0766, 0.0478, 25.7466]]

def style():
    names={f.name for f in font_manager.fontManager.ttflist}
    font='Times New Roman' if 'Times New Roman' in names else ('Liberation Serif' if 'Liberation Serif' in names else 'DejaVu Serif')
    plt.rcParams.update({'font.family':font,'font.weight':'bold','font.size':10,'axes.labelweight':'bold','axes.titleweight':'bold','axes.linewidth':0.9,'axes.unicode_minus':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path','figure.facecolor':'white','savefig.facecolor':'white'})

def axes_style(ax,grid=True):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.tick_params(direction='in',length=3,width=.8,labelsize=9)
    if grid: ax.grid(axis='y',color='#D9DEE3',linewidth=.45); ax.set_axisbelow(True)

def finish(fig,stem,panel):
    fig.text(.025,.975,panel,fontsize=12,fontweight='bold',ha='left',va='top')
    out=Path(__file__).resolve().parent
    if out.name=='codes' and (out.parent/'figures').is_dir(): out=out.parent/'figures'
    for ext in ['.pdf','.svg','_1200dpi.png']:
        path=out/(stem+ext); fig.savefig(str(path),dpi=DPI if ext.endswith('.png') else 150,facecolor='white'); print('Saved:',path)
    if SHOW: plt.show()
    plt.close(fig)

def main():
    style(); fig,ax=plt.subplots(figsize=(5.9,3.7)); fig.subplots_adjust(left=.13,right=.98,bottom=.22,top=.87)
    xs=np.arange(1,7)
    bp=ax.boxplot(DATA,positions=xs,widths=.55,patch_artist=True,showfliers=False,medianprops={'color':'#222222','linewidth':1.1},whiskerprops={'linewidth':.9},capprops={'linewidth':.9})
    rng=np.random.RandomState(36)
    for i,(box,y) in enumerate(zip(bp['boxes'],DATA)):
        box.set(facecolor=COLORS[i],alpha=.30,edgecolor=COLORS[i],linewidth=1.1)
        ax.scatter(xs[i]+rng.uniform(-.16,.16,len(y)),y,c=COLORS[i],s=23,edgecolors='white',linewidths=.45,zorder=4)
        ax.scatter(xs[i],np.mean(y),marker='D',s=27,c='white',edgecolors='#333333',linewidths=.8,zorder=5)
    ax.set_xticks(xs); ax.set_xticklabels([g+'\n('+str(len(y))+'/10)' for g,y in zip(GROUPS,DATA)])
    ax.set_ylim(-.8,35); ax.set_ylabel('SCAPS PCE (%)'); ax.set_title('Back-simulated efficiency by strategy',fontsize=11,pad=8)
    ax.legend(handles=[Line2D([],[],marker='D',markerfacecolor='white',markeredgecolor='#333333',linestyle='None',label='Mean',markersize=5)],loc='lower left',frameon=False,fontsize=9)
    axes_style(ax); finish(fig,'Run36a_PCE_Distribution','(a)')
if __name__=="__main__": main()
