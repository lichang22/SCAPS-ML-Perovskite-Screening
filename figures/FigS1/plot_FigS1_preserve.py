from pathlib import Path
import re, json, argparse
import fitz
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent
SRC=ROOT; OUT=ROOT
font='Times New Roman' if any(f.name=='Times New Roman' for f in font_manager.fontManager.ttflist) else 'Liberation Serif'
plt.rcParams.update({'font.family':font,'font.size':9,'axes.labelsize':9,'axes.titlesize':9.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.7,'mathtext.fontset':'stix'})
BLUE='#4F81BD'; TEAL='#397B73'; GOLD='#B68B4D'; RED='#A64E50'
report={}
def save(fig,n):
    for ext in ('pdf','svg','png'):
        fig.savefig(OUT/f'FigS{n}_final.{ext}',dpi=1200 if ext=='png' else 300,facecolor='white')
    fig.savefig(ROOT/f'FigS{n}_preview.png',dpi=140,facecolor='white'); plt.close(fig)
def source(n): return fitz.open(SRC/f'FigS{n}_archived.pdf')
def axes_rects(ds,lo,hi): return [d['rect'] for d in ds if d['fill']==(1,1,1) and lo<d['rect'].width<hi and abs(d['rect'].height-d['rect'].width)<2]
def ticks(ds,r):
    black=[d['rect'] for d in ds if d['type']=='fs' and d['fill']==(0,0,0)]
    x=sorted(a.x0 for a in black if a.width<.01 and abs(a.y1-r.y1)<.04 and r.x0-.02<=a.x0<=r.x1+.02 and a.height>1)
    y=sorted((a.y0 for a in black if a.height<.01 and abs(a.x0-r.x0)<.04 and r.y0-.02<=a.y0<=r.y1+.02 and a.width>1),reverse=True)
    return np.array(x),np.array(y)
def s1():
    doc=source(1); p=doc[0]; ds=p.get_drawings(); rects=axes_rects(ds,160,180)
    assert len(rects)==4
    # Add fold statistics in empty inter-panel margin, directly below each plot's original x-axis label.
    # Extend the original page at the bottom, rather than covering any data.
    new=fitz.open(); q=new.new_page(width=p.rect.width,height=p.rect.height+16)
    q.show_pdf_page(p.rect,doc,0)
    for i,r in enumerate(rects):
        text=['Fold R²: 0.6690 ± 0.2024','Fold R²: 0.7358 ± 0.0714','Fold R²: 0.5057 ± 0.0849','Fold R²: 0.7755 ± 0.0208'][i]
        q.insert_textbox(fitz.Rect(r.x0,r.y1+22,r.x1,r.y1+35),text,fontsize=7.5,fontname='tiro',align=1,color=(.18,.20,.22))
    r=rects[3]; x,y=ticks(ds,r); assert len(x)==4 and len(y)==4
    xx=x[0]+33.16*(x[1]-x[0])/10; yy=y[0]+33.16*(y[1]-y[0])/10
    q.draw_line((xx,r.y0),(xx,r.y1),color=(.60,.25,.25),width=.7,dashes='[3 2] 0',overlay=True)
    q.draw_line((r.x0,yy),(r.x1,yy),color=(.60,.25,.25),width=.7,dashes='[3 2] 0',overlay=True)
    q.insert_text((r.x0+5,yy+9),'33.16% SQ reference',fontsize=7.1,fontname='tiro',color=(.60,.25,.25))
    dest=OUT/'FigS1_final.pdf'; new.save(dest,garbage=4,deflate=True); new.close(); doc.close()
    d=fitz.open(dest); page=d[0]; page.get_pixmap(dpi=1200,alpha=False).save(OUT/'FigS1_final.png'); page.get_pixmap(dpi=150,alpha=False).save(ROOT/'FigS1_preview.png'); (OUT/'FigS1_final.svg').write_text(page.get_svg_image(),encoding='utf-8')
    report['S1']='Archived scatter raster preserved; fold mean/SD and both SQ reference lines added; family colouring pending raw row-linked OOF.'

if __name__=='__main__': s1()
