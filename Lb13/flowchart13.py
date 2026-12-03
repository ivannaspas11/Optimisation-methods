"""Блок-схема табличного симплекс-методу -> lr13_flowchart.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

fig, ax = plt.subplots(figsize=(11, 14))
ax.set_xlim(-7, 13); ax.set_ylim(-1.5, 18.6); ax.axis("off")
EC, FC = "#1f3b5c", "#eef4fb"

def box(x, y, w, h, text, fs=9.5, rounded=False, double=False):
    st = "round,pad=0.02,rounding_size=0.4" if rounded else "square,pad=0.02"
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle=st, fc=FC, ec=EC, lw=1.6))
    if double:
        ax.plot([x - w/2 + 0.3]*2, [y - h/2, y + h/2], color=EC, lw=1.6); ax.plot([x + w/2 - 0.3]*2, [y - h/2, y + h/2], color=EC, lw=1.6)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)

def diamond(x, y, w, h, text, fs=9.5):
    ax.add_patch(Polygon([(x, y + h/2), (x + w/2, y), (x, y - h/2), (x - w/2, y)], closed=True, fc="#fff6e0", ec=EC, lw=1.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)

def arrow(pts, label=None, lpos=None):
    for a, b in zip(pts[:-2], pts[1:-1]): ax.plot([a[0], b[0]], [a[1], b[1]], color=EC, lw=1.5)
    ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color=EC, lw=1.5))
    if label: ax.text(lpos[0], lpos[1], label, fontsize=10, fontweight="bold", color="#8a1c1c", ha="center", va="center")

box(0, 17.4, 5.2, 0.9, "Початок", rounded=True)
box(0, 15.7, 8.4, 1.4, "1  Ввести c, A, b (b ≥ 0); додати s_j\nбазис = {s_j};  k = 0")
box(0, 13.7, 8.4, 1.4, "2  Скласти таблицю k:\nрядки  A | I | b,  рядок Z = (−c | 0 | 0)")
diamond(0, 11.4, 6.2, 2.4, "3  у рядку Z є\nвід'ємні?")
box(0, 8.9, 9.6, 1.3, "4  ведучий стовпець c:\nнайбільш від'ємний (Данциг) або найменший номер (Бленд)")
diamond(0, 6.6, 6.2, 2.4, "5  у стовпці c є\nдодатні елементи?")
box(0, 4.2, 8.4, 1.3, "6  ведучий рядок r:  min b_i / a_ic  по a_ic > 0")
box(0, 2.1, 8.4, 1.3, "7  перерахунок Гаусса–Жордана за (r, c)\nбазис[r] = c;  k = k + 1", double=True)
box(9.0, 11.4, 5.2, 1.5, "8  ОПТИМУМ: x* з b\n(небазисні = 0),\nZ* = остання клітинка,\nтіньові ціни = рядок Z під s_j", fs=9)
box(9.0, 6.6, 5.2, 1.4, "9  Z НЕОБМЕЖЕНА\n(область розв'язку відкрита\nв напрямку c)", fs=9)
box(9.0, 9.0, 3.4, 0.8, "Кінець", rounded=True)

arrow([(0, 16.95), (0, 16.4)]); arrow([(0, 15.0), (0, 14.4)]); arrow([(0, 13.0), (0, 12.6)])
arrow([(0, 10.2), (0, 9.55)], "так", (0.4, 9.9))
arrow([(3.1, 11.4), (6.4, 11.4)], "ні", (4.7, 11.75))
arrow([(0, 8.25), (0, 7.8)])
arrow([(0, 5.4), (0, 4.85)], "так", (0.4, 5.1))
arrow([(3.1, 6.6), (6.4, 6.6)], "ні", (4.7, 6.95))
arrow([(0, 3.55), (0, 2.75)])
arrow([(9.0, 10.65), (9.0, 9.4)]); arrow([(9.0, 5.9), (9.0, 8.6)]) if False else None
arrow([(9.0, 5.9), (9.0, 5.2)]) if False else None
arrow([(-4.2, 2.1), (-5.5, 2.1), (-5.5, 13.7), (-4.2, 13.7)])
ax.plot([9.0, 9.0], [7.3, 8.6], color=EC, lw=1.5); ax.annotate("", xy=(9.0, 8.6), xytext=(9.0, 7.3), arrowprops=dict(arrowstyle="-|>", color=EC, lw=1.5))
ax.text(-6.8, 18.2, "Блок-схема табличного симплекс-методу (Данциг)", fontsize=13, fontweight="bold", va="center")
fig.savefig("lr13_flowchart.png", dpi=130, bbox_inches="tight")