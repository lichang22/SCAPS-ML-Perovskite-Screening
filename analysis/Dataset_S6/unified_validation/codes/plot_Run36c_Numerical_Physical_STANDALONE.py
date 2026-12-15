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

DATA={'strict': [[9.0, 0.0, 90.0, 0.0], [7.0, 0.0, 70.0, 0.0], [8.0, 0.0, 80.0, 0.0], [9.0, 0.0, 90.0, 0.0], [7.0, 0.0, 70.0, 0.0], [6.0, 0.0, 60.0, 0.0]], 'relaxed': [[9.0, 0.0, 90.0, 0.0], [7.0, 0.0, 70.0, 0.0], [8.0, 0.0, 80.0, 0.0], [9.0, 0.0, 90.0, 0.0], [9.0, 1.0, 90.0, 11.11111111111111], [8.0, 0.0, 80.0, 0.0]]}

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
    style(); fig,axs=plt.subplots(2,1,figsize=(5.9,5.0)); fig.subplots_adjust(left=.15,right=.98,bottom=.1,top=.87,hspace=.48)
    x=np.arange(6); width=.34; colors=['#398E85','#D6A052']
    for i,mode in enumerate(['strict','relaxed']):
        d=np.asarray(DATA[mode]); pos=x+(i-.5)*width
        for ax,k in zip(axs,[2,3]):
            ax.bar(pos,d[:,k],width=width,color=colors[i],edgecolor='white',linewidth=.4,zorder=3,label=mode.capitalize())
            for j,v in enumerate(d[:,k]):
                text=('%d/10'%d[j,0]) if k==2 else ('%d/%d'%(d[j,1],d[j,0]))
                ax.text(pos[j],v+(2 if k==2 else .45),text,ha='center',va='bottom',fontsize=7.4,color=colors[i],rotation=0)
    for ax in axs:
        ax.set_xticks(x); ax.set_xticklabels(GROUPS); axes_style(ax)
    axs[0].set_ylabel('Numerical pass (%)'); axs[0].set_ylim(0,112); axs[1].set_ylabel('Physical flags (%)'); axs[1].set_ylim(0,15)
    handles,labels=axs[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.57,.925),ncol=2,frameon=False,fontsize=9)
    fig.suptitle('Numerical acceptance and physical screening',fontsize=11,y=.97)
    finish(fig,'Run36c_Numerical_Physical','(c)')
if __name__=="__main__": main()
