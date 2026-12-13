import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# 1. 全局绘图风格
# =========================================================
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.linewidth"] = 1.5
plt.rcParams["xtick.direction"] = "in"
plt.rcParams["ytick.direction"] = "in"


# =========================================================
# 2. 读取 Excel 数据
# =========================================================
excel_file = "SCAPS_89_Baseline_Origin_Ready.xlsx"

df = pd.read_excel(
    excel_file,
    sheet_name="Origin_PCE_Plot"
)

x = df["Global_Index"].to_numpy()
before = df["Before_PCE_pct"].to_numpy()
after = df["After_PCE_pct"].to_numpy()


# =========================================================
# 3. 创建画布
# =========================================================
fig, ax = plt.subplots(figsize=(12, 6.2))


# =========================================================
# 4. 优化前后连接线
# =========================================================
for xi, y0, y1 in zip(x, before, after):
    ax.plot(
        [xi, xi],
        [y0, y1],
        color="gray",
        linewidth=0.6,
        alpha=0.35,
        zorder=1
    )


# =========================================================
# 5. 优化前散点
# =========================================================
ax.scatter(
    x,
    before,
    s=30,
    color="#1f77b4",
    edgecolors="none",
    label="Before optimization",
    zorder=3
)


# =========================================================
# 6. 优化后散点
# =========================================================
ax.scatter(
    x,
    after,
    s=30,
    color="#ff7f0e",
    edgecolors="none",
    label="After optimization",
    zorder=3
)


# =========================================================
# 7. 三类材料体系分界线
# =========================================================
ax.axvline(
    37.5,
    linestyle="--",
    linewidth=1.0,
    color="#2b7bba",
    alpha=0.65
)

ax.axvline(
    62.5,
    linestyle="--",
    linewidth=1.0,
    color="#2b7bba",
    alpha=0.65
)


# =========================================================
# 8. 三类材料体系名称
# =========================================================
ax.text(
    19,
    37.5,
    r"A$_3$BX$_3$ (37)",
    ha="center",
    va="center",
    fontsize=16
)

ax.text(
    50,
    37.5,
    r"A$_3$BX (25)",
    ha="center",
    va="center",
    fontsize=16
)

ax.text(
    76,
    37.5,
    r"ABX$_3$ (27)",
    ha="center",
    va="center",
    fontsize=16
)


# =========================================================
# 9. 坐标范围
# =========================================================
ax.set_xlim(0, 90)

# 给接近 0 的点留一点空间
ax.set_ylim(-0.5, 40)

ax.set_xticks(np.arange(0, 91, 10))
ax.set_yticks(np.arange(0, 41, 5))


# =========================================================
# 10. 坐标轴标题
# =========================================================
ax.set_xlabel(
    "Device architecture index",
    fontsize=17,
    fontweight="bold",
    labelpad=8
)

ax.set_ylabel(
    "PCE (%)",
    fontsize=17,
    fontweight="bold",
    labelpad=8
)


# =========================================================
# 11. 主刻度
# =========================================================
ax.tick_params(
    axis="both",
    which="major",
    direction="in",
    length=7,
    width=1.5,
    labelsize=14,
    top=False,
    right=False,
    bottom=True,
    left=True
)


# =========================================================
# 12. 次刻度
# =========================================================
ax.minorticks_on()

ax.tick_params(
    axis="both",
    which="minor",
    direction="in",
    length=3.5,
    width=1.0,
    top=False,
    right=False,
    bottom=True,
    left=True
)


# =========================================================
# 13. 四边框
# =========================================================
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1.5)
    spine.set_color("black")


# =========================================================
# 14. 不显示网格
# =========================================================
ax.grid(False)


# =========================================================
# 15. 图例
# 放在绘图区外上方，并整体居中
# =========================================================
ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    frameon=False,
    ncol=2,
    fontsize=14,
    handletextpad=0.6,
    columnspacing=2.2,
    borderaxespad=0
)


# =========================================================
# 16. 调整版面
# =========================================================
plt.subplots_adjust(
    left=0.09,
    right=0.985,
    bottom=0.15,
    top=0.87
)


# =========================================================
# 17. 保存 900 dpi PNG
# =========================================================
plt.savefig(
    "SCAPS_89_PCE_before_after_900dpi.png",
    dpi=900,
    bbox_inches="tight"
)


# =========================================================
# 18. 保存 PDF 矢量图
# =========================================================
plt.savefig(
    "SCAPS_89_PCE_before_after.pdf",
    bbox_inches="tight"
)


# =========================================================
# 19. 保存 SVG 矢量图
# =========================================================
plt.savefig(
    "SCAPS_89_PCE_before_after.svg",
    bbox_inches="tight"
)


# =========================================================
# 20. 显示图片
# =========================================================
plt.show()


print("绘图完成！")
print("PNG：SCAPS_89_PCE_before_after_900dpi.png")
print("PDF：SCAPS_89_PCE_before_after.pdf")
print("SVG：SCAPS_89_PCE_before_after.svg")