# -*- coding: utf-8 -*-
"""Standalone Run37 figure: embedded audited data; no CSV required."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
DPI=1200
SHOW=False
fontnames={x.name for x in font_manager.fontManager.ttflist}
font=next(x for x in ['Times New Roman','Liberation Serif','DejaVu Serif'] if x in fontnames)
plt.rcParams.update({'font.family':font,'font.size':11,'axes.labelweight':'bold','axes.titleweight':'bold','axes.linewidth':.9,'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix'})
BLUE='#4C78A8'; GOLD='#D6A052'; TEAL='#398E85'; RED='#BC6866'; GREY='#A4ADB7'

def boxed(ax, *, categorical=False):
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color('black'); sp.set_linewidth(.8); sp.set_zorder(10)
    ax.xaxis.set_ticks_position('bottom'); ax.yaxis.set_ticks_position('left')
    ax.tick_params(axis='both',which='both',direction='in',top=False,right=False,bottom=True,left=True,labeltop=False,labelright=False,width=.75,length=3)
    ax.tick_params(which='minor',length=1.5)
    if categorical: ax.tick_params(which='minor',length=0)

def finish(fig,stem,panel):
    boxed(fig.axes[0],categorical=True)
    fig.text(.02,.98,panel,fontsize=15,fontweight='bold',va='top')
    out=Path(__file__).resolve().parent
    if out.name=='codes': out=out.parent/'figures'
    out.mkdir(exist_ok=True)
    for ext in ['.pdf','.svg','.png']:
        fig.savefig(out/(stem+ext),dpi=DPI if ext.endswith('.png') else 150,facecolor='white')
    fig.savefig(out/(stem+'_preview.png'),dpi=150,facecolor='white')
    if SHOW: plt.show()
    plt.close(fig)
def style(ax):
    ax.spines[['top','right']].set_visible(False); ax.tick_params(direction='in',length=3)

DATA=[[0.0, -0.0109096150292945, -0.019499549143379, -0.0305333998005934], [-0.1579038952095684, -0.0865371729450276, -0.04621280432822, -0.2903788634097581], [-0.4293248554546375, 0.0405434825323784, -1.1401706194107013, -1.5246631058282452], [0.0571304637618278, -0.0012504479540706, -1.3614541094197596, -1.306171589095808], [-0.0123782671483882, -0.0029124583888789, 0.0389019579126651, 0.023887556494072], [-0.0034913061187731, -0.0001423708338673, 0.0411903083781102, 0.0375830888840081], [0.2140802152204348, -0.6734567386086044, 0.2013332481611993, -0.2606462493771299]]
LABELS=['ZnO 3 → 2', 'PTAA 2 → 1', 'TiO$_2$ 2 → 1', 'Cu$_2$O 4 → 1', 'Cu$_2$O 4 → 3', 'Cu$_2$O 4 → 5', 'Mg$_3$SbCl$_3$ 2 → 1']

fig,ax=plt.subplots(figsize=(6.5,4.2));fig.subplots_adjust(left=.30,right=.86,bottom=.16,top=.85)
d=np.asarray(DATA);lim=max(abs(d.min()),abs(d.max()));im=ax.pcolormesh(np.arange(5)-.5,np.arange(8)-.5,d,cmap=LinearSegmentedColormap.from_list('sensitivity',['#A34E4C','#F7F7F7','#26776D']),norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),shading='flat',rasterized=False);ax.set_ylim(6.5,-.5)
ax.set_xticks(range(4),['$V_{oc}$','$J_{sc}$','FF','PCE']);ax.set_yticks(range(7),LABELS)
for i in range(7):
    for j in range(4):
        v=d[i,j];ax.text(j,i,('0.00' if abs(v)<.005 else f'{v:+.2f}'),ha='center',va='center',fontsize=10,color='white' if abs(v)>.60*lim else '#202020')
ax.tick_params(length=0);ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,7,1),minor=True);ax.grid(which='minor',color='white',linewidth=1);ax.tick_params(which='minor',length=0)
cbar=fig.colorbar(im,ax=ax,pad=.025);cbar.set_label('Relative change (%)',fontsize=10)
fig.text(.5,.93,'Relative photovoltaic parameter changes',ha='center',fontweight='bold',fontsize=12)
finish(fig,'Run37d_Photovoltaic_Sensitivity','(b)')
