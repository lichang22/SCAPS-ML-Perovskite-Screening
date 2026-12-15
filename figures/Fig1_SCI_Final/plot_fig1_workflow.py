"""Fig. 1: reproducible scientific vector workflow, final manuscript revision.
Run: python plot_fig1_workflow.py (requires matplotlib).
No input CSV required. Values are transcribed from the revised manuscript;
see README_CN.txt for source mapping. Coordinates are in inches, top down.
"""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
from matplotlib.lines import Line2D

parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--dpi',type=int,default=1200)
args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
fonts={f.name for f in font_manager.fontManager.ttflist}
font=next(f for f in ('Times New Roman','Liberation Serif','DejaVu Serif') if f in fonts)
plt.rcParams.update({'font.family':font,'font.size':8.5,'mathtext.fontset':'stix',
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white',
 'axes.unicode_minus':False})
W,H=7.10,6.35
fig=plt.figure(figsize=(W,H),facecolor='white'); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W);ax.set_ylim(H,0);ax.axis('off')
ink='#25343C'; muted='#51636C'; rule='#D7DFE2'; blue='#466C8B'; teal='#397B73'; gold='#9B7035'; plum='#776584'
BL='#E9EFF4'; TE='#E7F1EE'; GO='#F5EEE2'; PL='#F0ECF3'; train='#DCE8F2'; test='#F3E6CF'
L,R,PW=.23,3.79,3.05

def text(x,y,s,size=8.5,weight='normal',color=ink,ha='left',va='center',**kw):
    return ax.text(x,y,s,fontsize=size,fontweight=weight,color=color,ha=ha,va=va,linespacing=1.12,**kw)
def rect(x,y,w,h,c,edge='none',lw=.6):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor=edge,linewidth=lw))
def line(x1,y1,x2,y2,c=rule,lw=.65,ls='-'):
    ax.add_line(Line2D([x1,x2],[y1,y2],color=c,linewidth=lw,linestyle=ls,solid_capstyle='butt'))
def arrow(x1,y1,x2,y2,c=muted,lw=.9,ls='-'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=8.5,color=c,linewidth=lw,linestyle=ls,shrinkA=0,shrinkB=0))
def header(x,y,letter,title,c):
    text(x,y,letter,11,'bold');text(x+.29,y,title,11,'bold',c);line(x,y+.16,x+PW,y+.16,c,1.35)
def pair(x,y,name,n,c):
    text(x,y,n,17,'bold',c);text(x+.64,y+.018,name,8.8)
def section(x,y,s,c): text(x,y,s,9.1,'bold',c)

# A — database construction and descriptors
header(L,.23,'(a)','SCAPS-1D database',blue)
section(L+.04,.57,'Device architecture',blue); section(L+1.27,.57,'Database coverage',blue)
x=L+.07;y=.76;w=1.00
layers=[('FTO',.16,'#DCE5E8'),('ETL',.18,'#AFC8DD'),('Absorber',.39,'#E5CCA2'),('HTL',.18,'#B7D9D0'),('Au',.14,'#CEB579')]
for n,h,c in layers:
    rect(x,y,w,h,c,'white',.65);text(x+w/2,y+h/2,n,8.6,'bold',ha='center');y+=h
pair(L+1.27,.84,'baseline architectures','89',blue)
pair(L+1.27,1.18,'absorber materials','75',blue)
text(L+1.27,1.52,'10,011',19,'bold',blue);text(L+1.27,1.72,'unique configurations',8.8)
# proportional family distribution
x=L+.04;y=1.91;bw=PW-.08;counts=[3319,3101,3591];cols=[blue,teal,'#B68B4D']; names=[r'A$_3$BX$_3$',r'A$_3$BX',r'ABX$_3$']
for i,(n,c,name) in enumerate(zip(counts,cols,names)):
    seg=bw*n/10011;rect(x,y,seg,.115,c,'white',.45);text(x+seg/2,y+.24,name+'  '+f'{n:,}',8.4,'bold',c,ha='center');x+=seg
line(L,2.28,L+PW,2.28)
section(L+.04,2.43,'24 numerical descriptors',blue)
x=L+.04;y=2.57;w=PW-.08
rect(x,y,w*15/24,.19,blue);rect(x+w*15/24,y,w*9/24,.19,teal)
text(x+w*15/48,y+.095,'15 fixed material',8.4,'bold','white',ha='center')
text(x+w*(15/24+9/48),y+.095,'9 adjustable',8.4,'bold','white',ha='center')
text(x,2.87,'Band gap, affinity, permittivity, mobilities',8.1)
text(x,3.04,r'Thickness, doping, defects  |  Targets: $V_{\mathrm{OC}}$, $J_{\mathrm{SC}}$, FF, PCE',8.1)

# B — leakage-aware validation, schematic group IDs and actual metrics
header(R,.23,'(b)','Leakage-aware validation',teal)
text(R+.04,.57,'Validation protocol',8.5,'bold');text(R+1.67,.57,'Train',8.5,'bold',blue,ha='center');text(R+2.30,.57,'Test',8.5,'bold',gold,ha='center');text(R+PW-.03,.57,r'PCE $R^2$',8.5,'bold',ha='right')
rows=[('Random split','ABAC','AC','0.9909'),('Absorber-grouped','AABB','CC','0.7812'),('ETL/HTL-grouped','PPQQ','RR','0.7300')]
for i,(label,tr,te,score) in enumerate(rows):
    y=.78+.34*i
    if i%2==0: rect(R,y-.025,PW,.29,'#F6F8F8')
    text(R+.04,y+.12,label,8.5,'bold')
    for j,letter in enumerate(tr):
        x=R+1.28+j*.195;rect(x,y+.02,.175,.20,train,'#8FAAC0',.5);text(x+.0875,y+.12,letter,8.4,'bold',blue,ha='center')
    for j,letter in enumerate(te):
        x=R+2.11+j*.195;rect(x,y+.02,.175,.20,test,'#C3A16D',.5);text(x+.0875,y+.12,letter,8.4,'bold',gold,ha='center')
    text(R+PW-.03,y+.12,score,10.1,'bold',teal,ha='right')
    line(R,y+.265,R+PW,y+.265)
text(R+.04,1.87,'Group IDs are schematic. Random: held-out test;',8.2,color=muted)
text(R+.04,2.04,'grouped: pooled out-of-fold (OOF) scores.',8.2,color=muted)
line(R,2.19,R+PW,2.19)
section(R+.04,2.35,'Model development and interpretation',teal)
text(R+.04,2.54,'RF / XGBoost / LightGBM / CatBoost',8.6,'bold')
text(R+.04,2.71,'Grouped: 5 outer / 3 inner; absorber weights',8.4)
text(R+.04,2.87,'24 + 3 inputs; controlled ablation and baselines',8.4)
text(R+.04,3.04,'Native importance / SHAP / permutation',8.4)

# C — initial screening, keeping original 20 + 20 + 20 attempts explicit
header(L,3.43,'(c)','Physics-constrained screening',gold)
text(L+PW/2,3.75,'Material-profile-preserving candidate generation',8.7,'bold',ha='center')
for i,(n,s,c,fw) in enumerate([('2,000,000','generated','#E4EBF1',2.94),('1,936,926','basic checks','#D3E3EB',2.65),('1,929,733','physical checks','#CEE4DB',2.36)]):
    y=3.92+.26*i;cx=L+PW/2
    ax.add_patch(Polygon([(cx-fw/2,y),(cx+fw/2,y),(cx+fw/2-.09,y+.22),(cx-fw/2+.09,y+.22)],closed=True,facecolor=c,edgecolor='white',linewidth=.6))
    text(cx,y+.11,n+'  |  '+s,9,'bold',ha='center')
text(L+PW/2,4.77,r'$V_{\mathrm{OC}} < E_{\mathrm{g}}/q$     and     $\mathrm{PCE} \leq \mathrm{SQ}(E_{\mathrm{g}})$',9.1,'bold',ha='center')
# branch rule and arrows
cx=L+PW/2; centers=[L+.50,L+1.525,L+2.55]
line(cx,4.88,cx,4.99,muted,.85);line(centers[0],4.99,centers[-1],4.99,muted,.85)
for k,(head,sub,c,fill) in enumerate([('ML consensus','Cross-model ranking',blue,BL),('Random','control',teal,TE),('Rule-based','control',gold,GO)]):
    xx=centers[k];arrow(xx,4.99,xx,5.10)
    text(xx,5.23,head,9,'bold',c,ha='center');text(xx,5.39,sub,8.1,ha='center')
    rect(xx-.46,5.50,.92,.24,fill,c,.6);text(xx,5.62,'20 attempts',9,'bold',c,ha='center')
text(cx,5.89,'Initial SCAPS-1D back-validation: 60 attempts',8.6,'bold',ha='center')

# D — physical assessment, completed paired reconstruction and rescreening
header(R,3.43,'(d)','Physical assessment and refinement',plum)
section(R+.04,3.75,'Physical diagnosis',plum)
text(R+.04,3.92,'J–V / QE checks; recombination, doping, interfaces',8.4)
# Numerical comparison in the representative historical device, not invented plot points.
text(R+.04,4.13,r'CsSnI$_3$ device PCE (%)',8.4,'bold')
# honest horizontal scale with two actual PCE values
xmin,xmax=R+1.35,R+PW-.12; ymin=4.29
pos=lambda n:xmin+(n-30)/10*(xmax-xmin)
line(xmin,ymin,xmax,ymin,'#C6CFD3',.7)
for v in [30,35,40]:
    px=pos(v);line(px,ymin-.035,px,ymin+.04,'#A8B4BA',.65);text(px,ymin+.13,str(v),8.0,color=muted,ha='center')
arrow(pos(37.6536),ymin,pos(31.7809),ymin,plum,1.1)
ax.scatter([pos(37.6536),pos(31.7809)],[ymin,ymin],s=25,c=[gold,teal],edgecolors='white',linewidths=.5,zorder=5)
text(pos(37.6536),4.14,'37.65',8.5,'bold',gold,ha='center');text(pos(31.7809),4.14,'31.78',8.5,'bold',teal,ha='center')
text(R+.04,4.33,'No radiative term\n→ effective term',8.1,color=muted)
line(R,4.58,R+PW,4.58)
section(R+.04,4.73,'Paired database reconstruction',plum)
# two restrained quantitative callouts
rect(R+.04,4.86,1.41,.45,PL);rect(R+1.56,4.86,1.45,.45,PL)
text(R+.745,4.99,'1,442',14,'bold',plum,ha='center');text(R+.745,5.18,'matched configurations',8.2,ha='center')
text(R+2.285,4.99,'86 → 11',14,'bold',plum,ha='center');text(R+2.285,5.18,'SQ exceedances (P0 → P1)',8.2,ha='center')
text(R+.04,5.47,'Retrain on matched labels; rescreen the candidate pool',8.35,'bold',plum)
text(R+.04,5.63,'1,687,027 common eligible ML candidates',8.4)
text(R+.04,5.79,'4 ML + 2 controls; 10 each (51 primary + 1 exploratory)',8.2)
text(R+.04,5.95,'38/51 primary devices pass strict numerical checks',8.4,'bold')
# clear stage connectors, not decoration; clockwise feedback in external right gutter.
arrow(L+PW+.045,1.36,R-.045,1.36)
line(R+1.52,3.15,R+1.52,3.23,muted,.85);line(L+1.52,3.23,R+1.52,3.23,muted,.85);arrow(L+1.52,3.23,L+1.52,3.34)
arrow(L+PW+.045,4.55,R-.045,4.55)
# Feedback enters the validation panel; distinct dashed purple path with no pending wording.
line(R+PW+.03,5.47,7.00,5.47,plum,.9,'--');line(7.00,5.47,7.00,2.35,plum,.9,'--');arrow(7.00,2.35,R+PW+.025,2.35,plum,.9,'--')
# restrained bottom legend and final audit line in caption rather than extra clutter
line(.23,6.08,6.84,6.08)
line(.36,6.18,.62,6.18,muted,.9);text(.68,6.18,'Completed workflow',8.0,color=muted)
line(2.20,6.18,2.46,6.18,plum,.9,'--');text(2.52,6.18,'Completed reconstruction / retraining feedback',8.0,color=muted)
text(6.84,6.18,'Simulation study',8.0,color=muted,ha='right')
# Exact-size exports; vector PDF/SVG and lossless 1200 dpi PNG.
for ext in ['pdf','svg','png']:
    fig.savefig(args.output/f'Research_Workflow_Visual.{ext}',dpi=args.dpi if ext=='png' else 300,facecolor='white')
plt.close(fig)
print(f'Font: {font} | {W} × {H} in | PNG {args.dpi} dpi | {args.output}')
