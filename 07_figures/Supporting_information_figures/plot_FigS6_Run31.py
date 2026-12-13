# -*- coding: utf-8 -*-
"""Figure S6: real Run31 data embedded; no external CSV required."""
from pathlib import Path
import csv
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

DATA = 'Candidate_ID,Run24_PCE_Pred,Run22_PCE_Pred,Run22_Physical_Pass\nR26_CAND_1330237,32.841762812660306,33.66979128189342,False\nR26_CAND_1373394,32.78941136278087,33.01923103314357,False\nR26_CAND_0030106,32.73539698116984,33.145885190800705,False\nR26_CAND_1776256,32.71587639599235,33.33905686276029,False\nR26_CAND_1011827,32.70616035801716,33.27258228051058,False\nR26_CAND_0695518,32.66932298487549,32.891657595814124,False\nR26_CAND_1901254,32.640212307036606,33.563034932107776,False\nR26_CAND_0289515,32.50309114226828,33.301823064084175,False\nR26_CAND_1794856,32.46793082589237,32.540694911581454,True\nR26_CAND_1202393,32.68797345679244,32.29602713325298,True\nR26_CAND_1641786,32.75659533945007,32.252792446878786,True\nR26_CAND_1163495,32.65772630286851,32.242541405826,True\nR26_CAND_1920288,32.63028468103282,32.2127150964531,True\nR26_CAND_1559489,32.78911955216665,32.15088828088999,True\nR26_CAND_0190273,32.55008715563362,32.14057859096527,True\nR26_CAND_1099547,32.32864927040373,31.98479689476032,True\nR26_CAND_0240056,32.27909117350574,31.92280993467957,True\nR26_CAND_0515780,32.53763340776668,31.57965879730972,True\nR26_CAND_1143086,32.67257062934628,31.531964504370567,True\nR26_CAND_1556022,32.80733919727411,31.434504416331748,True\nR26_CAND_0801173,32.69584978001798,31.37924942672281,True\nR26_CAND_0066705,32.383063977500605,31.175178617320945,True\nR26_CAND_0284000,32.70144573958801,31.11646308253721,True\nR26_CAND_0987421,32.703170301664734,31.0491025571256,True\nR26_CAND_1723816,32.54083307045376,31.024747768057665,True\nR26_CAND_1578256,32.54044264953583,30.71443738609755,True\nR26_CAND_0517037,32.63125843293509,30.571979505464142,True\nR26_CAND_1019897,32.392998322034394,30.41765964777549,True\nR26_CAND_1452418,32.044683902909995,30.28031961585778,True\nR26_CAND_0820672,32.7266322458052,30.12237852307221,True\nR26_CAND_1964732,32.2056215056601,29.965547294985885,True\nR26_CAND_0370390,32.717429164859496,29.658494565373,True\nR26_CAND_1280285,32.73600742713941,29.63650315390603,True\n'

def main():
    rows = list(csv.DictReader(io.StringIO(DATA)))
    x = np.array([float(r["Run24_PCE_Pred"]) for r in rows])
    y = np.array([float(r["Run22_PCE_Pred"]) for r in rows])
    ok = np.array([r["Run22_Physical_Pass"].lower() == "true" for r in rows])
    assert len(x) == 33 and ok.sum() == 25
    assert len(set(r["Candidate_ID"] for r in rows)) == 33
    r = np.corrcoef(x, y)[0, 1]
    # PCE predictions in this dataset have no rank ties.
    assert len(np.unique(x)) == len(np.unique(y)) == len(x)
    rho = np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]
    mae = np.mean(np.abs(y-x))
    fonts = set(f.name for f in font_manager.fontManager.ttflist)
    family = next((f for f in ["Times New Roman", "Liberation Serif", "DejaVu Serif"] if f in fonts), "DejaVu Serif")
    plt.rcParams.update({"font.family":family, "font.weight":"bold",
        "font.size":9, "axes.labelweight":"bold", "axes.linewidth":1.0,
        "pdf.fonttype":42, "ps.fonttype":42, "svg.fonttype":"path",
        "axes.unicode_minus":False})
    fig, ax = plt.subplots(figsize=(89/25.4, 94/25.4))
    fig.subplots_adjust(left=.19, right=.965, bottom=.15, top=.79)
    lo, hi = 29.3, 34.1
    ax.plot([lo,hi],[lo,hi], "--", color="#626262", linewidth=1.0, zorder=1)
    ax.axhline(33.16, color="#A75743", linestyle=":", linewidth=1.15, zorder=1)
    ax.axvline(33.16, color="#A75743", linestyle=":", linewidth=1.15, zorder=1)
    ax.scatter(x[ok], y[ok], s=24, c="#4C78A8", edgecolors="#253E55", linewidths=.45, zorder=3)
    ax.scatter(x[~ok], y[~ok], s=32, marker="^", c="#E4A45E", edgecolors="#704921", linewidths=.5, zorder=4)
    ax.set(xlim=(lo,hi), ylim=(lo,hi), xticks=[30,31,32,33,34], yticks=[30,31,32,33,34])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Absorber-grouped predicted PCE (%)", fontsize=8.5, labelpad=5)
    ax.set_ylabel("Random-split predicted PCE (%)", fontsize=8.5, labelpad=5)
    ax.tick_params(direction="in", length=3.5, width=.9, labelsize=8.5)
    for label in ax.get_xticklabels()+ax.get_yticklabels(): label.set_fontweight("bold")
    ax.text(.045,.77,"n = 33\nPearson r = %.3f\nSpearman rho = %.3f\nMAE = %.3f pp"%(r,rho,mae),
            transform=ax.transAxes, va="top", ha="left", fontsize=8, fontweight="bold")
    handles=[
        Line2D([0],[0],marker="o",linestyle="None",markerfacecolor="#4C78A8",markeredgecolor="#253E55",markersize=5,label="Random-split check passed (25)"),
        Line2D([0],[0],marker="^",linestyle="None",markerfacecolor="#E4A45E",markeredgecolor="#704921",markersize=5.5,label="Random-split SQ exceedance (8)"),
        Line2D([0],[0],color="#626262",linestyle="--",label="y = x"),
        Line2D([0],[0],color="#A75743",linestyle=":",label="33.16% reference")]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.53,.98),ncol=1,
               frameon=False,fontsize=8,handlelength=2.0,labelspacing=.35)
    folder=Path(__file__).resolve().parent
    stem=folder/"FigS6_Run31_CrossModel_PCE"
    for ext in ["pdf","svg","png"]:
        fig.savefig(str(stem)+"."+ext,dpi=1200 if ext=="png" else 300,facecolor="white")
    fig.savefig(str(folder/"FigS6_preview.png"),dpi=200,facecolor="white")
    plt.close(fig)
    print("Font: %s | 33 candidates | Pearson %.6f | Spearman %.6f | MAE %.6f"%(family,r,rho,mae))
    print("Saved:",folder)

if __name__=="__main__":
    main()
