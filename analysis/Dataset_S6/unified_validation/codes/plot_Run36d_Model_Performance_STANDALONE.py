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

DATA={'strict': [[3.3490414267296367, 5.692899942122823, 0.8085129664077032], [3.7188508994245897, 6.391167175521503, 0.5531239741766059], [3.5846884383329534, 6.1572568871049365, 0.7559908086223875], [3.669738506373808, 5.655569753785506, 0.58682569208885]], 'relaxed': [[3.1501802442797917, 5.456660393862033, 0.8408556843043513], [3.5751046233793424, 6.129675043696786, 0.638116846284742], [3.503787399053173, 5.928503020125231, 0.7985576533506199], [3.555459469941878, 5.440400719218258, 0.6676120249574589]]}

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
    style(); fig,axs=plt.subplots(1,2,figsize=(6.4,3.65),gridspec_kw={'width_ratios':[1.22,1]}); fig.subplots_adjust(left=.11,right=.98,bottom=.19,top=.80,wspace=.35)
    d=np.asarray(DATA['strict']); x=np.arange(4); w=.32
    for j,(label,col) in enumerate([('MAE','#4C78A8'),('RMSE','#D6A052')]):
        pos=x+(j-.5)*w; axs[0].bar(pos,d[:,j],width=w,color=col,label=label,zorder=3)
        for xx,yy in zip(pos,d[:,j]): axs[0].text(xx,yy+.12,'%.2f'%yy,ha='center',va='bottom',fontsize=7.3)
    axs[1].bar(x,d[:,2],width=.57,color=COLORS[:4],zorder=3)
    for xx,yy in zip(x,d[:,2]): axs[1].text(xx,yy+.025,'%.3f'%yy,ha='center',va='bottom',fontsize=8)
    axs[0].set_ylabel('Prediction error (pp)'); axs[0].set_ylim(0,7.5); axs[0].legend(loc='upper center',bbox_to_anchor=(.5,1.16),ncol=2,frameon=False,fontsize=8.5)
    axs[1].set_ylabel('Spearman correlation'); axs[1].set_ylim(0,1.0)
    for ax in axs:
        ax.set_xticks(x); ax.set_xticklabels(MODELS,rotation=20,ha='right'); axes_style(ax)
    fig.suptitle('Paired model evaluation (n = 38)',fontsize=11,y=.96)
    finish(fig,'Run36d_Model_Performance','(d)')
if __name__=="__main__": main()
