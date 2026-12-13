# -*- coding: utf-8 -*-
"""Fig. 1, data-driven scientific workflow. Python 3.7 compatible.
All numerical inputs are embedded, no external CSV required.
Sources: original database summary; Run22 10-seed, R24 and Run28 summaries;
Run30 filter summary, Run31 selection; 28 sensitivity experiments.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent / 'Figure_outputs'
OUT.mkdir(parents=True, exist_ok=True)
fonts = {f.name for f in font_manager.fontManager.ttflist}
FONT = 'Times New Roman' if 'Times New Roman' in fonts else 'Liberation Serif'
plt.rcParams.update({'font.family': FONT, 'font.weight': 'bold', 'font.size': 9,
    'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': FONT + ':italic',
    'mathtext.bf': FONT + ':bold', 'mathtext.default': 'bf', 'pdf.fonttype': 42,
    'ps.fonttype': 42, 'svg.fonttype': 'none', 'axes.unicode_minus': False})
INK='#243440'; MUTED='#50616B'; RULE='#D6DEE2'; BLUE='#4C78A8'; TEAL='#398E85'; GOLD='#C38C3E'; PURPLE='#78638E'; RED='#B45C52'; PALE='#E9EFF3'
fig=plt.figure(figsize=(8.2,7.1),facecolor='white')
# Outer margins reserve a narrow dedicated feedback lane.
positions=[(.045,.55,.433,.39),(.525,.55,.433,.39),(.045,.065,.433,.39),(.525,.065,.433,.39)]
axes=[]
for pos in positions:
    a=fig.add_axes(pos); a.set_xlim(0,100); a.set_ylim(0,100); a.axis('off'); axes.append(a)

def txt(a,x,y,s,size=9,ha='left',color=INK,va='center',**kw):
    return a.text(x,y,s,fontsize=size,ha=ha,va=va,color=color,fontweight='bold',**kw)
def line(a,x1,y1,x2,y2,c=RULE,lw=.75,ls='-'):
    a.plot([x1,x2],[y1,y2],color=c,lw=lw,ls=ls,solid_capstyle='round',clip_on=False)
def arr(a,x1,y1,x2,y2,c=MUTED,ls='-',scale=9):
    a.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=scale,lw=1.0,color=c,linestyle=ls,shrinkA=0,shrinkB=0,clip_on=False))
def rect(a,x,y,w,h,fc,ec='none',lw=.7):
    a.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,linewidth=lw))
def header(a,letter,title,c):
    txt(a,-1,105,letter,12.5,color=INK,va='bottom',clip_on=False)
    txt(a,9,105,title,11.7,color=c,va='bottom',clip_on=False)
    line(a,0,101,100,101,c,1.5)

# (a) Device cross section + measured database composition and descriptor representation.
a=axes[0]; header(a,'(a)','SCAPS-1D database',BLUE)
txt(a,1,95,'Device architecture',9.5)
# Schematic stack, layer thicknesses intentionally not to scale.
stack=[('FTO',8,'#D6E1E7'),('ETL',8,'#B8D0E5'),('Absorber',17,'#E7C790'),('HTL',8,'#B2D9D1'),('Au',6,'#D8BD78')]
y=43
for name,h,col in reversed(stack):
    rect(a,2,y,36,h,col,ec='white',lw=.8); txt(a,20,y+h/2,name,9,ha='center'); y+=h
# dimensions/architecture counts, not decorative.
txt(a,43,95,'Database coverage',9.5)
txt(a,43,86,'89',17,color=BLUE); txt(a,57,86,'baseline architectures',9)
txt(a,43,76,'75',17,color=BLUE); txt(a,57,76,'absorber materials',9)
txt(a,43,66,'10,011',17,color=BLUE); txt(a,43,59,'unique configurations',9)
# actual family counts as segmented proportional strip
counts=[3319,3101,3591]; fam=[r'$\mathrm{A_3BX_3}$',r'$\mathrm{A_3BX}$',r'$\mathrm{ABX_3}$']; cols=[BLUE,TEAL,GOLD]
x=43
for n,c in zip(counts,cols):
    w=55*n/10011.0; rect(a,x,48,w,6,c); x+=w
for i,(n,f,c) in enumerate(zip(counts,fam,cols)):
    xx=43+i*19; rect(a,xx,42.7,2.1,2.1,c); txt(a,xx+3,44,f,8.8); txt(a,xx+9,39.2,'{:,}'.format(n),8.8,ha='center')
line(a,0,35,100,35)
txt(a,1,30,'24 numerical descriptors',10.2,color=BLUE)
# Proportional feature groups; 15+9
rect(a,2,20,60,6,BLUE); rect(a,62,20,36,6,TEAL)
txt(a,32,23,'15 fixed material',9,ha='center',color='white'); txt(a,80,23,'9 adjustable',9,ha='center',color='white')
txt(a,2,14,'Band gap, affinity, permittivity, mobilities',8.8); txt(a,98,8,'Thickness, doping, defects',8.8,ha='right')
txt(a,2,0.7,r'Targets: $V_{\mathrm{OC}}$, $J_{\mathrm{SC}}$, FF and PCE',9.5)

# (b) Fold schematics, real model performance and interpretation.
a=axes[1]; header(a,'(b)','Leakage-aware validation',TEAL)
txt(a,1,94,'Validation protocol',9.5); txt(a,48,94,'Train',9,ha='center',color=BLUE); txt(a,73,94,'Test',9,ha='center',color=GOLD); txt(a,98,94,r'PCE $R^2$',9,ha='right')
rows=[('Random split',list('ABAC'),list('AC'),.9925347598),('Absorber-grouped',list('AABB'),list('CC'),.7811968215),('ETL/HTL-grouped',list('PPQQ'),list('RR'),.7300230421)]
for i,(name,tr,te,score) in enumerate(rows):
    y=81-i*16
    txt(a,1,y,name,9.2)
    for j,l in enumerate(tr):
        x=34+j*7.4; rect(a,x,y-4,6.6,8,'#DFEAF4',BLUE,.5); txt(a,x+3.3,y,l,9,ha='center',color=BLUE)
    for j,l in enumerate(te):
        x=66+j*7.4; rect(a,x,y-4,6.6,8,'#F7E8D1',GOLD,.5); txt(a,x+3.3,y,l,9,ha='center',color='#80551E')
    txt(a,98,y,'{:.3f}'.format(score),10.3,ha='right',color=TEAL)
    line(a,0,y-7.3,100,y-7.3)
txt(a,1,39,'Group IDs are illustrative; random: 10-split mean;',8.8,color=MUTED)
txt(a,1,34,'grouped: pooled OOF scores.',8.8,color=MUTED)
line(a,0,29,100,29)
txt(a,1,24,'Model development',10,color=TEAL)
txt(a,1,18,'RF / XGBoost / LightGBM / CatBoost',8.8)
txt(a,1,12,'Grouped: 5 outer / 3 inner; absorber weights',8.8)
txt(a,1,6,'Grouped: 24 + 3 inputs; ablation and baselines',8.8)
txt(a,1,0,'SHAP and permutation importance',8.8)

# (c) Quantitative filter pipeline + three controlled branches.
a=axes[2]; header(a,'(c)','Physics-constrained screening',GOLD)
txt(a,50,95,'Material-profile-preserving candidate generation',9.1,ha='center')
# widths schematic to keep stage labels readable, counts are exact.
for y,w,col,num,lab in [(85,94,'#E4EBF2','2,000,000','generated'),(73,80,'#D3E3EC','1,936,926','R24 basic checks'),(61,66,'#C1DED7','1,929,733','physical checks')]:
    top=w; bot=w-7
    a.add_patch(Polygon([(50-top/2,y+5),(50+top/2,y+5),(50+bot/2,y-5),(50-bot/2,y-5)],closed=True,facecolor=col,edgecolor='white',lw=.7))
    txt(a,50,y,num+'  |  '+lab,9.7,ha='center')
txt(a,50,52,r'$V_{\mathrm{OC}}<E_{\mathrm{g}}/q$; PCE $\leq$ SQ($E_{\mathrm{g}}$)',9.3,ha='center')
txt(a,50,46,'Screening widths schematic',8.8,ha='center',color=MUTED)
# Branching from common pool, ranking only on ML route.
line(a,50,42,50,39,MUTED,1); line(a,17,39,83,39,MUTED,1)
for x in (17,50,83): arr(a,x,39,x,34)
txt(a,17,30,'ML consensus',9.4,ha='center',color=BLUE)
txt(a,17,24,'R24 / R22',9,ha='center'); txt(a,17,18,'33 cross-checked',8.8,ha='center')
txt(a,50,30,'Random',9.4,ha='center',color=TEAL); txt(a,50,24,'control',9,ha='center')
txt(a,83,30,'Rule-based',9.4,ha='center',color=GOLD); txt(a,83,24,'control',9,ha='center')
for x,c in [(17,BLUE),(50,TEAL),(83,GOLD)]:
    rect(a,x-13,6,26,8,c); txt(a,x,10,'20 devices',9.1,ha='center',color='white')
txt(a,50,0,'SCAPS back-validation: 60 + earlier shortlist of 20',8.9,ha='center')

# (d) Actual sensitivity results as compact paired plot; ongoing feedback.
a=axes[3]; header(a,'(d)','Physical assessment and refinement',PURPLE)
txt(a,1,95,'J–V coverage and band-gap-dependent SQ checks',9.1)
txt(a,1,87,'28 sensitivity simulations',10.2,color=PURPLE)
# actual A01 and E02 PCE endpoints; not generic example
pairs=[(r'$\mathrm{CsSnI_3}$',37.65,29.86),(r'$\mathrm{RbPbI_3}$',34.91,30.80),(r'$\mathrm{Sr_3SbI_3}$',32.85,24.04),(r'$\mathrm{K_3BrO}$',33.78,27.29)]
scale=lambda v: 32+(v-22)/18*64
for v in (25,30,35,40):
    x=scale(v); line(a,x,44,x,74,RULE,.6); txt(a,x,40,str(v),8.8,ha='center',color=MUTED)
for i,(name,bef,aft) in enumerate(pairs):
    y=70-i*7.6; txt(a,1,y,name,9.3)
    line(a,scale(aft),y,scale(bef),y,'#8998A0',1.4)
    a.plot(scale(bef),y,'o',ms=5.1,color=GOLD,markeredgecolor='white',markeredgewidth=.5)
    a.plot(scale(aft),y,'o',ms=5.1,color=TEAL,markeredgecolor='white',markeredgewidth=.5)
a.plot(3,80,'o',ms=5.1,color=GOLD); txt(a,7,80,'Original',8.8); a.plot(37,80,'o',ms=5.1,color=TEAL); txt(a,41,80,'Combined settings',8.8)
txt(a,64,33,'PCE (%)',9,ha='center')
txt(a,1,26,'Radiative recombination / doping / interfaces',9)
line(a,0,21,100,21)
txt(a,1,16,'Paired database reconstruction',10.0,color=PURPLE)
txt(a,1,9,'P0: original; P1: radiative term; paired SCAPS labels',8.8)
txt(a,1,1,'Retraining and renewed screening (pending)',9.1,color=PURPLE)

# Figure-level connections: narrow gaps only, no crossing of text.
def farrow(p,q,c=MUTED,ls='-'):
    arrow = FancyArrowPatch(p,q,transform=fig.transFigure,arrowstyle='-|>',mutation_scale=11,lw=1.15,color=c,linestyle=ls,shrinkA=0,shrinkB=0)
    arrow.set_figure(fig)
    fig.patches.append(arrow)

def fline(xs,ys,c=MUTED,ls='-'):
    connector = Line2D(xs,ys,transform=fig.transFigure,lw=1.05,color=c,linestyle=ls,solid_capstyle='round')
    connector.set_figure(fig)
    fig.lines.append(connector)

farrow((.482,.76),(.521,.76))
# b -> c is a routed transition through the row gutter, above lower titles.
fline([.743,.743,.26],[.539,.525,.525]); farrow((.26,.525),(.26,.504))
farrow((.482,.28),(.521,.28))
# d -> b: explicitly pending, avoid touching text and upper panel title.
fline([.960,.982,.982],[.068,.068,.563],PURPLE,'--'); farrow((.982,.563),(.962,.563),PURPLE,'--')
fig.text(.5,.024,'Solid arrows: completed stages   |   Dashed arrow: ongoing reconstruction and planned feedback',ha='center',va='center',fontsize=8.8,color=MUTED,fontweight='bold')
base=OUT/'Research_Workflow_Visual'
for ext in ('pdf','svg'):
    fig.savefig(str(base)+'.'+ext,facecolor='white')
fig.savefig(str(base)+'_preview.png',dpi=180,facecolor='white')
fig.savefig(str(base)+'.png',dpi=1200,facecolor='white')
plt.close(fig)
print('Font:',FONT,'\nSaved:',OUT)
