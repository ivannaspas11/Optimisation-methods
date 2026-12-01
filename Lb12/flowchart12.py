"""Блок-схема методу проєкції градієнта (Розен), -> lr12_flowchart.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

fig, ax = plt.subplots(figsize=(12, 15))
ax.set_xlim(-6.5, 15.5); ax.set_ylim(-1.5, 20.1); ax.axis("off")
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

box(0, 18.4, 5.6, 0.9, "Початок", rounded=True)
box(0, 16.7, 8.2, 1.4, "1  Ввести x⁽⁰⁾, ε, стіни (A, b)\nякщо x⁽⁰⁾ ∉ Ω: проєкція точки на стіну\nx′ = x − g/‖a‖²·a")
box(0, 14.8, 8.2, 1.2, "2  k = 0;  I = активні стіни в x⁽ᵏ⁾\n(g_j = 0 з точністю 10⁻⁹)")
box(0, 12.9, 8.2, 1.3, "3  P = I − Aᵀ(AAᵀ)⁻¹A за I  (I = ∅ → P = I)\nd = −P·∇F(x⁽ᵏ⁾)")
diamond(0, 10.7, 5.6, 2.2, "4  ‖d‖ ≤ ε ?")
# ліва гілка: ні -> крок вздовж стіни
box(0, 8.2, 8.2, 1.3, "7  h_max = min (b_j − a_jᵀx)/(a_jᵀd)\nза неактивними стінами, a_jᵀd > 0 (паркан)")
box(0, 6.2, 8.2, 1.2, "8  h = arg min φ(h), 0 ≤ h ≤ h_max\n(Свенн + золотий переріз)", double=True)
box(0, 4.2, 8.2, 1.4, "9  x⁽ᵏ⁺¹⁾ = x⁽ᵏ⁾ + h·d\nякщо h = h_max → стіну в I (точка на стіні)\nk = k + 1")
# права гілка: так -> множники
box(10.2, 10.7, 6.6, 1.3, "5  u = −(AAᵀ)⁻¹A·∇F(x⁽ᵏ⁾)\n(I = ∅ → u порожнє)")
diamond(10.2, 8.0, 4.8, 2.0, "6  усі u_j ≥ 0 ?")
box(10.2, 5.4, 5.4, 1.2, "стіну з min u\nвикинути з I", fs=9.5)
box(10.2, 2.9, 5.2, 1.6, "10  x* = x⁽ᵏ⁾,  λ = u,  F(x*)\nпорушення = 0 за побудовою", rounded=False)
box(10.2, 0.9, 3.4, 0.8, "Кінець", rounded=True)

arrow([(0, 17.95), (0, 17.4)]); arrow([(0, 16.0), (0, 15.4)]); arrow([(0, 14.2), (0, 13.55)]); arrow([(0, 12.25), (0, 11.8)])
arrow([(2.8, 10.7), (6.9, 10.7)], "так", (4.85, 11.05))
arrow([(0, 9.6), (0, 8.85)], "ні", (0.35, 9.2))
arrow([(0, 7.55), (0, 6.8)]); arrow([(0, 5.6), (0, 4.9)])
arrow([(10.2, 10.05), (10.2, 9.0)])
arrow([(10.2, 7.0), (10.2, 6.0)], "ні", (10.55, 6.5))
arrow([(10.2, 4.8), (10.2, 4.7)]) if False else None
arrow([(7.8, 5.4), (6.2, 5.4), (6.2, 13.4), (4.1, 13.4)])     # відпустили стіну -> до кроку 3
arrow([(12.6, 8.0), (14.0, 8.0), (14.0, 3.0), (12.8, 3.0)], "так", (13.4, 8.35))
arrow([(10.2, 2.1), (10.2, 1.3)])
arrow([(-4.1, 4.2), (-5.2, 4.2), (-5.2, 12.9), (-4.1, 12.9)])  # крок 9 -> до кроку 3
ax.text(-6.3, 19.7, "Блок-схема методу проєкції градієнта (Розен)", fontsize=13, fontweight="bold", va="center")
fig.savefig("lr12_flowchart.png", dpi=130, bbox_inches="tight")