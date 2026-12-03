"""ЛР 13. Симплекс-метод (Данциг): табличний симплекс у точних дробах, правила Данцига/Бленда,
Частина 1:  Z = 2x1 + 3x2 -> max,  x1 <= 3,  x2 <= 5,  4x1 + 3x2 <= 19,  x >= 0
Частина 2:  W = 3x1 + 8x2 -> min,  2x1 + 3x2 >= 17,  x1 <= 4,  x2 <= 8,  x >= 0
"""
import copy
from fractions import Fraction as Fr
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INF = float("inf")


# ======================= форматування =======================
def fs(v):
    v = Fr(v)
    return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"

def fpt(p): return "(" + "; ".join(fs(t) for t in p) + ")"


# ======================= симплекс-таблиця =======================
def build_max_tableau(c, A, b):
    """max c·x, A x <= b, b >= 0 -> таблиця: рядки A | I | b, рядок Z = (-c | 0 | 0). Базис {s_j}."""
    m, n = len(A), len(c)
    T = [[Fr(v) for v in A[i]] + [Fr(int(i == j)) for j in range(m)] + [Fr(b[i])] for i in range(m)]
    T.append([-Fr(v) for v in c] + [Fr(0)]*m + [Fr(0)])
    names = [f"x{j+1}" for j in range(n)] + [f"s{j+1}" for j in range(m)]
    basis = [n + i for i in range(m)]
    return T, basis, names

def print_table(T, basis, names, title):
    w = 7
    print(title)
    print(f"{'базис':>6}" + "".join(f"{nm:>{w}}" for nm in names) + f"{'b':>{w+1}}")
    for i, row in enumerate(T[:-1]):
        print(f"{names[basis[i]]:>6}" + "".join(f"{fs(v):>{w}}" for v in row[:-1]) + f"{fs(row[-1]):>{w+1}}")
    print(f"{'Z':>6}" + "".join(f"{fs(v):>{w}}" for v in T[-1][:-1]) + f"{fs(T[-1][-1]):>{w+1}}")

def vertex(T, basis, nvar):
    return [T[basis.index(j)][-1] if j in basis else Fr(0) for j in range(nvar)]

def pivot(T, r, c):
    p = T[r][c]
    T[r] = [v / p for v in T[r]]
    for i in range(len(T)):
        if i != r and T[i][c] != 0:
            f = T[i][c]
            T[i] = [a - f*q for a, q in zip(T[i], T[r])]

def simplex_run(T, basis, names, nvar=2, rule="dantzig", verbose=True, label="", zlabel="Z", zmul=1):
    """Табличний симплекс (max). Повертає таблиці, протокол переходів, статус. zmul=-1: показувати W = -Z."""
    m = len(basis); tables, proto = [], []
    k = 0
    while True:
        x = vertex(T, basis, nvar); Zv = zmul*T[-1][-1]
        tables.append((copy.deepcopy(T), list(basis)))
        zeros = [names[j] for j in range(len(names)) if j not in basis]
        if verbose:
            print_table(T, basis, names, f"Таблиця {k}{label}: базис {{{', '.join(names[j] for j in basis)}}}, вершина {fpt(x)}, {zlabel} = {fs(Zv)}; нулі (небазисні): {', '.join(zeros)}")
        neg = [j for j in range(len(names)) if T[-1][j] < 0]
        if not neg:
            proto.append(dict(k=k, x=x, Z=Zv, enter=None, leave=None, piv=None, ratios="", degenerate=False, basis=[names[j] for j in basis]))
            return dict(tables=tables, proto=proto, status="optimal", T=T, basis=basis, names=names)
        col = min(neg, key=lambda j: (T[-1][j], j)) if rule == "dantzig" else min(neg)
        rows = [(T[i][-1]/T[i][col], i) for i in range(m) if T[i][col] > 0]
        if not rows:
            proto.append(dict(k=k, x=x, Z=Zv, enter=names[col], leave=None, piv=None, ratios="немає додатних", degenerate=False, basis=[names[j] for j in basis]))
            if verbose: print(f"   стовпець {names[col]} без додатних елементів -> Z НЕОБМЕЖЕНА")
            return dict(tables=tables, proto=proto, status="unbounded", T=T, basis=basis, names=names)
        rmin = min(r for r, _ in rows); cand = [i for r, i in rows if r == rmin]
        row = cand[0] if rule == "dantzig" else min(cand, key=lambda i: basis[i])
        rat = ", ".join(f"{names[basis[i]]}: {fs(T[i][-1])}/{fs(T[i][col])} = {fs(r)}" for r, i in rows)
        deg = len(cand) > 1 or rmin == 0
        proto.append(dict(k=k, x=x, Z=Zv, enter=names[col], leave=names[basis[row]], piv=T[row][col], ratios=rat, degenerate=deg, basis=[names[j] for j in basis]))
        if verbose:
            print(f"   ведучий стовпець {names[col]} ({fs(T[-1][col])} у рядку Z), відношення b/a: {rat}; ведучий рядок {names[basis[row]]}, ведучий елемент {fs(T[row][col])}" + ("   [ВИРОДЖЕНИЙ крок]" if deg else ""))
        pivot(T, row, col); basis[row] = col; k += 1

def print_protocol(proto, zlabel="Z"):
    print(f"{'k':>2} {'вершина':<14}{zlabel:>8}  {'вводимо':<9}{'виводимо':<10}{'елемент':>8}  відношення")
    for p in proto:
        if p['enter'] is None:
            print(f"{p['k']:>2} {fpt(p['x']):<14}{fs(p['Z']):>8}  оптимум (у рядку Z немає від'ємних)")
        else:
            print(f"{p['k']:>2} {fpt(p['x']):<14}{fs(p['Z']):>8}  {p['enter']:<9}{(p['leave'] or '—'):<10}{(fs(p['piv']) if p['piv'] is not None else '—'):>8}  {p['ratios']}")


# ======================= двофазний метод =======================
def two_phase(cmin, cons, rule="dantzig", verbose=True):
    """min cmin·x, cons = [(a, sense, b)], sense '<=' або '>=', b >= 0. Повертає словник з таблицями обох фаз."""
    n, m = len(cmin), len(cons)
    art = [j for j, (a, s, b) in enumerate(cons) if s == ">="]
    ncol = n + m + len(art)
    names = [f"x{j+1}" for j in range(n)] + [f"s{j+1}" for j in range(m)] + [f"a{k+1}" for k in range(len(art))]
    T = []; basis = []
    for j, (a, s, b) in enumerate(cons):
        row = [Fr(v) for v in a] + [Fr(0)]*(m + len(art)) + [Fr(b)]
        row[n + j] = Fr(1) if s == "<=" else Fr(-1)
        if s == ">=": row[n + m + art.index(j)] = Fr(1); basis.append(n + m + art.index(j))
        else: basis.append(n + j)
        T.append(row)
    z = [Fr(0)]*ncol + [Fr(0)]
    for k in range(len(art)): z[n + m + k] = Fr(1)
    for i, bj in enumerate(basis):
        if bj >= n + m:
            z = [a - q for a, q in zip(z, T[i])]
    T.append(z)
    if verbose: print("--- ФАЗА 1: max(−Σa) (мінімізуємо суму штучних) ---")
    ph1 = simplex_run(T, basis, names, nvar=n, rule=rule, verbose=verbose, label=" (фаза 1)", zlabel="−Σa")
    W1 = ph1['T'][-1][-1]
    res = dict(ph1=ph1, names=names, n=n, m=m, art=art)
    if W1 != 0:
        res['status'] = "infeasible"; return res
    T, basis = ph1['T'], ph1['basis']
    # вигнати штучні з базису (вироджений випадок)
    for i in range(m):
        if basis[i] >= n + m:
            c_ = next((j for j in range(n + m) if T[i][j] != 0), None)
            if c_ is not None: pivot(T, i, c_); basis[i] = c_
    # фаза 2
    keep = list(range(n + m)) + [ncol]
    T2 = [[row[j] for j in keep] for row in T[:-1]]
    names2 = names[:n + m]
    z2 = [Fr(v) for v in cmin] + [Fr(0)]*m + [Fr(0)]        # max(-W): рядок = (-c_max) = (+cmin)
    for i, bj in enumerate(basis):
        if z2[bj] != 0:
            f = z2[bj]; z2 = [a - f*q for a, q in zip(z2, T2[i])]
    T2.append(z2)
    if verbose: print("\n--- ФАЗА 2: штучні змінні викинуто; рядок Z = −W виражено через базис ---")
    ph2 = simplex_run(T2, basis, names2, nvar=n, rule=rule, verbose=verbose, label=" (фаза 2)", zlabel="W", zmul=-1)
    res.update(ph2=ph2, status=ph2['status'])
    if ph2['status'] == "optimal":
        res['x'] = vertex(ph2['T'], ph2['basis'], n); res['W'] = -ph2['T'][-1][-1]
        res['y'] = ph2['T'][-1][n:n + m]
    return res


# ======================= геометрія: вершини перебором =======================
def solve2(a1, b1, a2, b2):
    det = a1[0]*a2[1] - a1[1]*a2[0]
    if det == 0: return None
    return (Fr(b1*a2[1] - a1[1]*b2)/det, Fr(a1[0]*b2 - b1*a2[0])/det)

def vertices_ineq(walls):
    """walls: список (a, b, назва): a·x <= b. Усі допустимі перетини пар прямих."""
    out = {}
    for i in range(len(walls)):
        for j in range(i + 1, len(walls)):
            p = solve2(walls[i][0], walls[i][1], walls[j][0], walls[j][1])
            if p is None: continue
            if all(Fr(w[0][0])*p[0] + Fr(w[0][1])*p[1] <= w[1] for w in walls):
                out.setdefault(p, set()).update({i, j})
                for k, w in enumerate(walls):
                    if Fr(w[0][0])*p[0] + Fr(w[0][1])*p[1] == w[1]: out[p].add(k)
    return out

def basic_solutions(A, b):
    """Усі C(n+m, m) базисних розв'язків системи [A | I] z = b (слайд 4)."""
    import itertools
    m, n = len(A), len(A[0]); names = [f"x{j+1}" for j in range(n)] + [f"s{j+1}" for j in range(m)]
    M = [[Fr(A[i][j]) for j in range(n)] + [Fr(int(i == k)) for k in range(m)] for i in range(m)]
    res = []
    for basis in itertools.combinations(range(n + m), m):
        sub = [[M[i][j] for j in basis] for i in range(m)]
        # метод Гаусса
        aug = [sub[i] + [Fr(b[i])] for i in range(m)]; ok = True
        for col in range(m):
            piv = next((r for r in range(col, m) if aug[r][col] != 0), None)
            if piv is None: ok = False; break
            aug[col], aug[piv] = aug[piv], aug[col]
            aug[col] = [v/aug[col][col] for v in aug[col]]
            for r in range(m):
                if r != col and aug[r][col] != 0:
                    f = aug[r][col]; aug[r] = [a - f*q for a, q in zip(aug[r], aug[col])]
        zeros = [names[j] for j in range(n + m) if j not in basis]
        if not ok: res.append((zeros, None, "паралельні стіни: перетину немає")); continue
        z = [Fr(0)]*(n + m)
        for r, j in enumerate(basis): z[j] = aug[r][-1]
        feas = all(v >= 0 for v in z)
        res.append((zeros, z, "допустимий (вершина)" if feas else "недопустимий: " + ", ".join(f"{names[j]} < 0" for j in range(n + m) if z[j] < 0)))
    return res


# ======================= метод Розена (ЛР 12) для порівняння =======================
def golden(phi, a, b, eps=1e-6):
    t = (np.sqrt(5) - 1)/2
    x1, x2 = b - t*(b - a), a + t*(b - a); f1, f2 = phi(x1), phi(x2)
    while b - a > eps:
        if f1 < f2: b, x2, f2 = x2, x1, f1; x1 = b - t*(b - a); f1 = phi(x1)
        else: a, x1, f1 = x1, x2, f2; x2 = a + t*(b - a); f2 = phi(x2)
    return (a + b)/2

def line_search_fenced(phi, hmax, delta0=0.01, eps=1e-6):
    pts, vals = [0.0], [phi(0.0)]; h, step = 0.0, delta0; fenced = False
    while True:
        hn = h + step
        if hn >= hmax: hn, fenced = hmax, True
        v = phi(hn); pts.append(hn); vals.append(v); h = hn
        if fenced: a, b = pts[-2], pts[-1]; break
        if v > vals[-2]: a = pts[-3] if len(pts) >= 3 else pts[0]; b = pts[-1]; break
        step *= 2
    hg = golden(phi, a, b, eps)
    return (hmax, True) if (fenced and hmax - hg <= 1e-5) else (hg, False)

def rosen_lp(c, A, b, labels, x0, eps=0.01, max_iter=50):
    """Розен для F = -c·x -> min при A x <= b (стіни включно з x >= 0). Старт x0."""
    A = np.array(A, float); b = np.array(b, float); c = np.array(c, float); m = len(b)
    gradF = -c; nf = [0]
    def F(x): nf[0] += 1; return -float(c @ x)
    x = np.array(x0, float); traj = [x.copy()]; log = []; ng = 0
    I = [j for j in range(m) if abs(A[j] @ x - b[j]) < 1e-9]
    k = 0; steps = []
    while k < max_iter:
        ng += 1
        AI = A[I] if I else np.zeros((0, len(x)))
        P = np.eye(len(x)) - AI.T @ np.linalg.solve(AI @ AI.T, AI) if I else np.eye(len(x))
        d = -P @ gradF; nd = np.linalg.norm(d)
        if nd <= eps:
            if not I: log.append("I = ∅, d = 0: оптимум усередині (у ЛП не буває)"); break
            u = -np.linalg.solve(AI @ AI.T, AI @ gradF)
            lab = ", ".join(f"u[{labels[j]}] = {uj:.4f}" for j, uj in zip(I, u))
            if (u >= -1e-9).all():
                log.append(f"I = {{{', '.join(labels[j] for j in I)}}}, d = 0: {lab}; усі ≥ 0 -> стоп"); return dict(x=x, u=u, I=I, traj=np.array(traj), log=log, steps=steps, nf=nf[0], ng=ng)
            jr = int(np.argmin(u))
            log.append(f"I = {{{', '.join(labels[j] for j in I)}}}, d = 0: {lab}; найменше u = {u[jr]:.4f} -> відпускаємо «{labels[I[jr]]}»")
            I.pop(jr); continue
        hmax, jhit = INF, None
        for j in range(m):
            if j not in I and A[j] @ d > 1e-12:
                hj = (b[j] - A[j] @ x)/(A[j] @ d)
                if hj < hmax: hmax, jhit = hj, j
        phi = lambda t: F(x + t*d)
        if np.isinf(hmax): raise RuntimeError("Z необмежена")
        h, hit = line_search_fenced(phi, hmax)
        xn = x + h*d
        if hit and jhit is not None:
            xn = xn - (A[jhit] @ xn - b[jhit])/(A[jhit] @ A[jhit])*A[jhit]; I.append(jhit)
        steps.append(dict(k=k, x=x.copy(), I=[labels[j] for j in (I[:-1] if hit else I)], d=d.copy(), hmax=hmax, h=h, xn=xn.copy(), Z=float(c @ xn),
                          wall=(labels[jhit] if hit else None)))
        x = xn; traj.append(x.copy()); k += 1
    raise RuntimeError("Розен не збігся")

def fr_unconstr(f, g, x0, eps=0.01, restart=2, max_iter=5000, ls_eps=1e-6):
    """Флетчер-Рівс (ЛР 9) для штрафної функції; лічильники у замиканнях."""
    cnt = {"nf": 0, "ng": 0}
    def F_(x): cnt["nf"] += 1; return f(x)
    def G_(x): cnt["ng"] += 1; return g(x)
    x = np.array(x0, float); gr = G_(x); d = -gr; k = 0
    while np.linalg.norm(gr) > eps and k < max_iter:
        phi = lambda h: F_(x + h*d)
        pts, vals = [0.0], [phi(0.0)]; h, step = 0.0, 0.01
        for _ in range(200):
            h += step; v = phi(h); pts.append(h); vals.append(v)
            if not (v <= vals[-2]): break
            step *= 2
        a = pts[-3] if len(pts) >= 3 else pts[0]
        hh = golden(phi, a, pts[-1], ls_eps)
        x = x + hh*d; gn = G_(x); beta = (gn @ gn)/(gr @ gr)
        if (k + 1) % restart == 0: beta = 0.0
        d = -gn + beta*d; gr = gn; k += 1
    return x, k, cnt

def penalty_lp(c, A, b, x0, r0=1.0, cfac=10.0, eps=0.01):
    A = np.array(A, float); b = np.array(b, float); c = np.array(c, float)
    x = np.array(x0, float); r = r0; tot_f = tot_g = 0; traj = [x.copy()]
    for _ in range(20):
        f = lambda z: -float(c @ z) + r*np.sum(np.maximum(0.0, A @ z - b)**2)
        g = lambda z: -c + 2*r*(A.T @ np.maximum(0.0, A @ z - b))
        x, it, cnt = fr_unconstr(f, g, x, ls_eps=min(1e-6, 1e-2/r)); tot_f += cnt["nf"]; tot_g += cnt["ng"]; traj.append(x.copy())
        s = np.maximum(0.0, A @ x - b)
        if r*np.sum(s**2) <= eps: break
        r *= cfac
    return dict(x=x, nf=tot_f, ng=tot_g, outer=len(traj) - 1, r=r, viol=float(s.max()), lam=2*r*s, traj=np.array(traj))


# ======================= головна програма =======================
def parse(s):
    return Fr(s)

def main():
    SEP = "=" * 120
    md = {}                                    # таблиці у markdown для README
    def md_table(T, basis, names, title, key):
        h = "| базис | " + " | ".join(names) + " | b |\n|---|" + "---:|"*(len(names) + 1) + "\n"
        rows = ""
        for i, r in enumerate(T[:-1]): rows += f"| {names[basis[i]]} | " + " | ".join(fs(v) for v in r) + " |\n"
        rows += "| **Z** | " + " | ".join(fs(v) for v in T[-1]) + " |\n"
        md[key] = f"**{title}**\n\n" + h + rows

    # ---------- П.0 постановка ----------
    c = [2, 3]; A = [[1, 0], [0, 1], [4, 3]]; b = [3, 5, 19]
    print(SEP); print("П.0 Постановка. Частина 1: Z = 2x1 + 3x2 -> max, x1 <= 3, x2 <= 5, 4x1 + 3x2 <= 19, x >= 0")
    print("Канонічна форма: x1 + s1 = 3;  x2 + s2 = 5;  4x1 + 3x2 + s3 = 19;  x, s >= 0   (s_j - невикористаний ресурс j)")
    print("Старт: x1 = x2 = 0 -> s = (3; 5; 19), Z = 0 (вершина (0; 0)); базис {s1, s2, s3}")
    print("\nУсі C(5,3) = 10 базисних розв'язків (нулі = активні стіни; допустимих має бути 5 = числу вершин):")
    print(f"{'два нулі':<12}{'x1':>6}{'x2':>6}{'s1':>6}{'s2':>6}{'s3':>6}   що це")
    nfeas = 0
    for zeros, z, what in basic_solutions(A, b):
        if z is None: print(f"{', '.join(zeros):<12}{'':>30}   {what}")
        else:
            print(f"{', '.join(zeros):<12}" + "".join(f"{fs(v):>6}" for v in z) + f"   {what}"); nfeas += what.startswith("допустимий")
    print(f"Допустимих базисів: {nfeas}")

    # ---------- П.1 самоперевірка ----------
    print("\n" + SEP); print("П.1 Самоперевірка на прикладах зі слайдів (Z = 3x1 + 5x2, x1 <= 4, 2x2 <= 12, 3x1 + 2x2 <= 18; двофазний W = 2x1 + 3x2)")
    T, bs, nm = build_max_tableau([3, 5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18])
    sd = simplex_run(T, bs, nm, verbose=False, rule="dantzig")
    xd = vertex(sd['T'], sd['basis'], 2); yd = sd['T'][-1][2:5]
    print(f"Данциг: таблиць {len(sd['tables'])}, x* = {fpt(xd)}, Z* = {fs(sd['T'][-1][-1])}, y = ({', '.join(fs(v) for v in yd)})   (слайд: 3, (2; 6), 36, (0; 3/2; 1))")
    T, bs, nm = build_max_tableau([3, 5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18])
    sb = simplex_run(T, bs, nm, verbose=False, rule="bland")
    print(f"Бленд: таблиць {len(sb['tables'])}, шлях {[fpt(p['x']) for p in sb['proto']]}, третій ведучий {sb['proto'][2]['enter']}, значення в рядку Z = {fs(sb['tables'][2][0][-1][2])}   (слайд: 4 таблиці, (0;0)→(4;0)→(4;3)→(2;6), s1 зі значенням −9/2)")
    tp = two_phase([2, 3], [([1, 1], ">=", 4), ([1, 0], "<=", 3), ([0, 1], "<=", 3)], verbose=False)
    n1 = len(tp['ph1']['tables']) - 1; n2 = len(tp['ph2']['tables']) - 1
    print(f"Двофазний: x* = {fpt(tp['x'])}, W* = {fs(tp['W'])}, переходів у фазі 1 = {n1}, у фазі 2 = {n2}   (слайд: (3; 1), 9, 2, 0)")
    ok = (len(sd['tables']) == 3 and xd == [2, 6] and sd['T'][-1][-1] == 36 and list(yd) == [0, Fr(3, 2), 1] and len(sb['tables']) == 4
          and tp['x'] == [3, 1] and tp['W'] == 9 and n1 == 2 and n2 == 0)
    print(f"Збіг зі слайдами: {'ТАК' if ok else 'НІ'}")
    # необмеженість і альтернативні оптимуми зі слайда 13
    T, bs, nm = build_max_tableau([1, 1], [[-1, 1], [1, -2]], [1, 2]); su = simplex_run(T, bs, nm, verbose=False)
    print(f"Необмеженість (Z = x1 + x2, −x1 + x2 <= 1, x1 − 2x2 <= 2): статус = {su['status']}  (слайд: необмежена)")
    T, bs, nm = build_max_tableau([3, 2], [[1, 0], [0, 1], [3, 2]], [4, 12, 18]); sa = simplex_run(T, bs, nm, verbose=False)
    zr = sa['T'][-1]; zeros_ = [sa['names'][j] for j in range(5) if j not in sa['basis'] and zr[j] == 0]
    print(f"Альтернативні оптимуми (c = (3; 2) ∥ стіні 3x1 + 2x2 = 18): Z* = {fs(zr[-1])}, нуль у рядку Z під небазисною {zeros_}  (слайд: Z = 18, нуль у рядку Z під небазисною s1)")

    # ---------- П.2 графічний контроль ----------
    print("\n" + SEP); print("П.2 Графічний контроль: вершини Ω і значення Z (перебір перетинів пар стін)")
    walls1 = [((1, 0), Fr(3), "x1 ≤ 3"), ((0, 1), Fr(5), "x2 ≤ 5"), ((4, 3), Fr(19), "4x1 + 3x2 ≤ 19"), ((-1, 0), Fr(0), "x1 ≥ 0"), ((0, -1), Fr(0), "x2 ≥ 0")]
    V = vertices_ineq(walls1)
    order = sorted(V, key=lambda p: np.arctan2(float(p[1]) - 2.3, float(p[0]) - 1.5))
    print(f"{'вершина':<14}{'активні стіни':<34}{'Z = 2x1 + 3x2':>14}  сусіди")
    vinfo = {}
    for i, p in enumerate(order):
        nb = [order[(i - 1) % len(order)], order[(i + 1) % len(order)]]
        vinfo[p] = dict(Z=2*p[0] + 3*p[1])
        print(f"{fpt(p):<14}{', '.join(walls1[k][2] for k in sorted(V[p])):<34}{fs(2*p[0] + 3*p[1]):>14}  {', '.join(fpt(q) for q in nb)}")
    best = max(V, key=lambda p: 2*p[0] + 3*p[1])
    print(f"Максимум Z серед п'яти вершин: Z = {fs(2*best[0] + 3*best[1])} у вершині {fpt(best)} (єдиний). Лінії рівня Z = 0, 6, 13, 15, 17 - паралельні, ⟂ c = (2; 3).")

    # ---------- П.3 Данциг ----------
    print("\n" + SEP); print("П.3 Частина 1: симплекс за правилом Данцига (найбільш від'ємний у рядку Z), повний перерахунок, точні дроби")
    T, bs, nm = build_max_tableau(c, A, b)
    dz = simplex_run(T, bs, nm, rule="dantzig")
    print("\nПротокол переходів (Данциг):"); print_protocol(dz['proto'])
    for k_, (Tk, bk) in enumerate(dz['tables']): md_table(Tk, bk, nm, f"Таблиця {k_}: базис {{{', '.join(nm[j] for j in bk)}}}, вершина {fpt(vertex(Tk, bk, 2))}, Z = {fs(Tk[-1][-1])}", f"dz{k_}")
    # ручні таблиці (виведені на папері)
    H = lambda rows: [[parse(v) for v in r.split()] for r in rows]
    hand_dz = [
        (["s1", "s2", "s3"], H(["1 0 1 0 0 3", "0 1 0 1 0 5", "4 3 0 0 1 19", "-2 -3 0 0 0 0"])),
        (["s1", "x2", "s3"], H(["1 0 1 0 0 3", "0 1 0 1 0 5", "4 0 0 -3 1 4", "-2 0 0 3 0 15"])),
        (["s1", "x2", "x1"], H(["0 0 1 3/4 -1/4 2", "0 1 0 1 0 5", "1 0 0 -3/4 1/4 1", "0 0 0 3/2 1/2 17"])),
    ]
    same = True
    for k_, ((Tk, bk), (hb, hT)) in enumerate(zip(dz['tables'], hand_dz)):
        same &= ([nm[j] for j in bk] == hb and Tk == hT)
    print(f"\nЗбіг ручних (виведених на папері) і машинних таблиць Данцига: {'ТАК' if same and len(dz['tables']) == 3 else 'НІ'} (3 таблиці)")

    # ---------- П.4 Бленд ----------
    print("\n" + SEP); print("П.4 Частина 1: правило Бленда (найменший номер від'ємного стовпця; при нічиї - найменший номер виведеної змінної)")
    T, bs, nm = build_max_tableau(c, A, b)
    bl = simplex_run(T, bs, nm, rule="bland")
    print("\nПротокол переходів (Бленд):"); print_protocol(bl['proto'])
    for k_, (Tk, bk) in enumerate(bl['tables']): md_table(Tk, bk, nm, f"Таблиця {k_} (Бленд): базис {{{', '.join(nm[j] for j in bk)}}}, вершина {fpt(vertex(Tk, bk, 2))}, Z = {fs(Tk[-1][-1])}", f"bl{k_}")
    hand_bl = [
        (["s1", "s2", "s3"], H(["1 0 1 0 0 3", "0 1 0 1 0 5", "4 3 0 0 1 19", "-2 -3 0 0 0 0"])),
        (["x1", "s2", "s3"], H(["1 0 1 0 0 3", "0 1 0 1 0 5", "0 3 -4 0 1 7", "0 -3 2 0 0 6"])),
        (["x1", "s2", "x2"], H(["1 0 1 0 0 3", "0 0 4/3 1 -1/3 8/3", "0 1 -4/3 0 1/3 7/3", "0 0 -2 0 1 13"])),
        (["x1", "s1", "x2"], H(["1 0 0 -3/4 1/4 1", "0 0 1 3/4 -1/4 2", "0 1 0 1 0 5", "0 0 0 3/2 1/2 17"])),
    ]
    same = True
    for (Tk, bk), (hb, hT) in zip(bl['tables'], hand_bl):
        same &= ([nm[j] for j in bk] == hb and Tk == hT)
    print(f"\nЗбіг ручних і машинних таблиць Бленда: {'ТАК' if same and len(bl['tables']) == 4 else 'НІ'} (4 таблиці)")
    print(f"Обидва правила завершили в одній вершині {fpt(vertex(bl['T'], bl['basis'], 2))}, Z = {fs(bl['T'][-1][-1])}; рядок Z однаковий: "
          f"{'ТАК' if bl['T'][-1] == dz['T'][-1] else 'НІ'}.")
    print(f"Шлях Данцига: {' → '.join(fpt(p['x']) for p in dz['proto'])}  (2 переходи);  Бленда: {' → '.join(fpt(p['x']) for p in bl['proto'])}  (3 переходи)")

    # ---------- П.5 контроль ----------
    print("\n" + SEP); print("П.5 Контрольні перевірки частини 1 (Данциг)")
    Tf = dz['T']; bf = dz['basis']; zrow = Tf[-1]
    nonb = [j for j in range(5) if j not in bf]
    xs = vertex(Tf, bf, 2)
    chk = [("рівно два переходи між вершинами", len(dz['tables']) - 1 == 2),
           ("оптимум єдиний і цілий", all(v.denominator == 1 for v in xs) and all(zrow[j] != 0 for j in nonb)),
           ("у рядку Z під небазисними немає нулів", all(zrow[j] != 0 for j in nonb)),
           ("вільні члени ніде не нульові (на жодній таблиці)", all(T_[i][-1] != 0 for T_, _ in dz['tables'] for i in range(3))),
           ("усі b ≥ 0 на кожній таблиці", all(T_[i][-1] >= 0 for T_, _ in dz['tables'] for i in range(3))),
           ("Z не спадає: 0 → 15 → 17", [p['Z'] for p in dz['proto']] == [0, 15, 17])]
    for nmc, okc in chk: print(f"   {'✓' if okc else '✗'} {nmc}")
    # інваріант: базисні стовпці одиничні
    inv = True
    for T_, bk in dz['tables']:
        for i, j in enumerate(bk):
            col = [T_[r][j] for r in range(4)]
            inv &= col == [Fr(int(r == i)) for r in range(3)] + [Fr(0)]
    print(f"   {'✓' if inv else '✗'} базисні стовпці одиничні, у рядку Z під ними нулі (всі таблиці)")
    print(f"   перевірка підстановкою: x* = {fpt(xs)}: x1 = {fs(xs[0])} ≤ 3 (запас s1 = {fs(Tf[0][-1] if False else vertex(Tf, bf, 5)[2])}), x2 = {fs(xs[1])} ≤ 5 (активне), 4x1 + 3x2 = {fs(4*xs[0] + 3*xs[1])} ≤ 19 (активне); Z = {fs(2*xs[0] + 3*xs[1])}")
    # перебір (графічна) звірка
    print(f"   збіг із графічним контролем: Z* = {fs(2*best[0] + 3*best[1])} у {fpt(best)} -> {'ТАК' if (best[0], best[1]) == (xs[0], xs[1]) else 'НІ'}")

    # ---------- П.6 тіньові ціни, двоїста ----------
    print("\n" + SEP); print("П.6 Тіньові ціни з кінцевого рядка Z, умова Куна-Таккера і двоїста задача")
    y = [zrow[2], zrow[3], zrow[4]]
    print(f"Кінцевий рядок Z = ({', '.join(fs(v) for v in zrow[:-1])} | {fs(zrow[-1])}); тіньові ціни y = (під s1; s2; s3) = ({', '.join(fs(v) for v in y)})")
    print("Зміст: Z = 17 − 3/2·s2 − 1/2·s3 (s1 не входить): +1 год цеху 2 → +3/2, +1 год цеху 3 → +1/2, ресурс 1 у надлишку (s1 = 2).")
    a_rows = [(0, 1), (4, 3)]; yy = [y[1], y[2]]
    lhs = (Fr(c[0]), Fr(c[1])); rhs = (sum(yj*a[0] for yj, a in zip(yy, a_rows)), sum(yj*a[1] for yj, a in zip(yy, a_rows)))
    print(f"Куна-Таккер: ∇Z = c = (2; 3);  Σ y_j·a_j по активних стінах (x2 ≤ 5: a2 = (0; 1), 4x1 + 3x2 ≤ 19: a3 = (4; 3)) = "
          f"{fs(yy[0])}·(0; 1) + {fs(yy[1])}·(4; 3) = {fpt(rhs)}  -> {'збігається ✓' if lhs == rhs else 'НЕ збігається ✗'}; стіна 1 неактивна, y1 = 0 (доповнююча нежорсткість s1·y1 = {fs(vertex(Tf, bf, 5)[2]*y[0])})")
    print("Двоїста задача:  W = 3y1 + 5y2 + 19y3 -> min,   y1 + 4y3 ≥ 2,   y2 + 3y3 ≥ 3,   y ≥ 0")
    dtp = two_phase([3, 5, 19], [([1, 0, 4], ">=", 2), ([0, 1, 3], ">=", 3)], verbose=False)
    print(f"Розв'язано двофазним методом (3 змінні y): y* = {fpt(dtp['x'])}, W* = {fs(dtp['W'])}; Z* = {fs(zrow[-1])} -> W* = Z*: {'ТАК ✓' if dtp['W'] == zrow[-1] else 'НІ ✗'}")
    print(f"   y* з двоїстої задачі збігається з рядком Z прямої: {'ТАК ✓' if list(dtp['x']) == y else 'НІ ✗'}; W(y) = 3·{fs(y[0])} + 5·{fs(y[1])} + 19·{fs(y[2])} = {fs(3*y[0] + 5*y[1] + 19*y[2])}")
    print("Обмеження двоїстої: y1 + 4y3 = 0 + 4·1/2 = 2 (= 2, активне); y2 + 3y3 = 3/2 + 3/2 = 3 (= 3, активне) -> прямі змінні x1, x2 > 0 (доповнююча нежорсткість).")

    # ---------- П.7 Розен ----------
    print("\n" + SEP); print("П.7 Метод Розена (ЛР 12) на частині 1 зі старту (0; 0): F = −Z = −2x1 − 3x2 (∇F = (−2; −3)), стіни: x1≤3, x2≤5, 4x1+3x2≤19, x1≥0, x2≥0")
    labels = ["x1≤3", "x2≤5", "4x1+3x2≤19", "x1≥0", "x2≥0"]
    Aw = [[1, 0], [0, 1], [4, 3], [-1, 0], [0, -1]]; bw = [3, 5, 19, 0, 0]
    ro = rosen_lp(c, Aw, bw, labels, [0, 0])
    for e in ro['log'][:1]: pass
    # друк у порядку подій: відпускання і кроки
    ev = list(ro['log']); st = list(ro['steps']); si = 0
    print(f"{'k':>2} {'x(k)':<16}{'I':<22}{'d = −P∇F':<14}{'hmax':>9}{'h':>9}  {'x(k+1)':<14}{'Z':>7}  паркан")
    for s_ in st:
        print(f"{s_['k']:>2} ({s_['x'][0]:.4g}; {s_['x'][1]:.4g})".ljust(19) + f"{{{', '.join(s_['I'])}}}".ljust(22) + f"({s_['d'][0]:.4g}; {s_['d'][1]:.4g})".ljust(14)
              + f"{s_['hmax']:>9.5f}{s_['h']:>9.5f}  " + f"({s_['xn'][0]:.4g}; {s_['xn'][1]:.4g})".ljust(14) + f"{s_['Z']:>7.3f}  " + (f"стіна «{s_['wall']}» → в I" if s_['wall'] else ""))
    print("Події (d = 0 -> множники u = −(AAᵀ)⁻¹A∇F, відпускання стіни з u < 0):")
    for e in ev: print("   · " + e)
    print(f"Розен: x* = ({ro['x'][0]:.6f}; {ro['x'][1]:.6f}), Z = {2*ro['x'][0] + 3*ro['x'][1]:.6f}, кроків {len(st)}, NF = {ro['nf']}, N∇F = {ro['ng']}, активні стіни {[labels[j] for j in ro['I']]}, u = ({', '.join(f'{v:.4f}' for v in ro['u'])})")
    Ar = np.array([Aw[j] for j in ro['I']], float)
    print(f"   перевірка ∇F = −Aᵀu: −Aᵀu = {np.round(-Ar.T @ ro['u'], 6)}, ∇F = (−2; −3)")
    path_r = [tuple(np.round(p, 6)) for p in ro['traj']]
    print(f"Шлях Розена: {' → '.join('(' + '; '.join(f'{t:g}' for t in p) + ')' for p in path_r)}  vs  симплекс Данцига: {' → '.join(fpt(p['x']) for p in dz['proto'])}")
    mult_ok = np.allclose(sorted(ro['u']), sorted([float(y[1]), float(y[2])]), atol=1e-4)
    print(f"Множники Розена u(x2≤5; 4x1+3x2≤19) = ({ro['u'][ro['I'].index(1)]:.4f}; {ro['u'][ro['I'].index(2)]:.4f}) = тіньовим цінам (y2; y3) = ({fs(y[1])}; {fs(y[2])}): {'ТАК ✓' if mult_ok else 'НІ'}")
    print("Відпускання на старті: u(x1≥0) = −2, u(x2≥0) = −3 -> відпускаємо x2≥0 (найменше u) = вибір Данцига (−3 у рядку Z, ввести x2); у вершині (0; 5): u(x1≥0) = −2 -> відпускаємо x1≥0 (ввести x1).")
    print("   Те саме правило: −u_j = коефіцієнт у рядку Z під відповідною змінною; ‘відпустити стіну’ = ‘ввести змінну в базис’; паркан h_max = мінімальне відношення b/a.")
    pl = penalty_lp(c, Aw, bw, [0, 0])
    print(f"Штраф ЛР 11 на тій самій задачі (r0 = 1, c = 10, ε = 0.01, FR): x ≈ ({pl['x'][0]:.5f}; {pl['x'][1]:.5f}), Z = {2*pl['x'][0] + 3*pl['x'][1]:.5f}, порушення max g = {pl['viol']:.2e}, "
          f"зовнішніх {pl['outer']}, NΦ = {pl['nf']}, N∇Φ = {pl['ng']}, 2r·s = ({', '.join(f'{v:.3f}' for v in pl['lam'] if v > 1e-6)}), r_кін = {pl['r']:g}")
    print("Підсумок за вартістю: симплекс - 2 перерахунки, 0 обчислень F, 0 градієнтів, відповідь точна; Розен - NF/N∇F див. вище; штраф - наближена відповідь з порушенням.")

    # ---------- П.8 частина 2 ----------
    print("\n" + SEP); print("П.8 Частина 2: W = 3x1 + 8x2 -> min, 2x1 + 3x2 ≥ 17, x1 ≤ 4, x2 ≤ 8, x ≥ 0 - двофазний метод")
    print("Канонічна форма: 2x1 + 3x2 − s1 + a1 = 17;  x1 + s2 = 4;  x2 + s3 = 8;  x, s, a ≥ 0 (s1 - надлишок, a1 - штучна)")
    print("Мінімум → максимум: Z = −W = −3x1 − 8x2; у фазі 1 максимізуємо −a1. При x = 0 було б s1 = −17 < 0 (початок поза Ω), тому потрібна штучна змінна.\n")
    tp2 = two_phase([3, 8], [([2, 3], ">=", 17), ([1, 0], "<=", 4), ([0, 1], "<=", 8)], verbose=True)
    print("\nПротокол фази 1:"); print_protocol(tp2['ph1']['proto'], zlabel="−a1")
    print("Протокол фази 2:"); print_protocol(tp2['ph2']['proto'], zlabel="W")
    for k_, (Tk, bk) in enumerate(tp2['ph1']['tables']): md_table(Tk, bk, tp2['names'], f"Фаза 1, таблиця {k_}: базис {{{', '.join(tp2['names'][j] for j in bk)}}}, вершина {fpt(vertex(Tk, bk, 2))}", f"p1_{k_}")
    for k_, (Tk, bk) in enumerate(tp2['ph2']['tables']): md_table(Tk, bk, tp2['names'][:5], f"Фаза 2, таблиця {k_}: базис {{{', '.join(tp2['names'][j] for j in bk)}}}, вершина {fpt(vertex(Tk, bk, 2))}, W = {fs(-Tk[-1][-1])}", f"p2_{k_}")
    hand1 = [(["a1", "s2", "s3"], H(["2 3 -1 0 0 1 17", "1 0 0 1 0 0 4", "0 1 0 0 1 0 8", "-2 -3 1 0 0 0 -17"])),
             (["x2", "s2", "s3"], H(["2/3 1 -1/3 0 0 1/3 17/3", "1 0 0 1 0 0 4", "-2/3 0 1/3 0 1 -1/3 7/3", "0 0 0 0 0 1 0"]))]
    hand2 = [(["x2", "s2", "s3"], H(["2/3 1 -1/3 0 0 17/3", "1 0 0 1 0 4", "-2/3 0 1/3 0 1 7/3", "-7/3 0 8/3 0 0 -136/3"])),
             (["x2", "x1", "s3"], H(["0 1 -1/3 -2/3 0 3", "1 0 0 1 0 4", "0 0 1/3 2/3 1 5", "0 0 8/3 7/3 0 -36"]))]
    # узгодити порядок рядків: ручні таблиці записані у порядку рядків машинних
    same = True
    for (Tk, bk), (hb, hT) in zip(tp2['ph1']['tables'], hand1): same &= (Tk == hT and [tp2['names'][j] for j in bk] == hb)
    p2n = tp2['names'][:5]
    for (Tk, bk), (hb, hT) in zip(tp2['ph2']['tables'], hand2): same &= (Tk == hT and [p2n[j] for j in bk] == hb)
    print(f"\nЗбіг ручних і машинних таблиць двофазного методу: {'ТАК' if same else 'НІ'}")
    print(f"Відповідь: x* = {fpt(tp2['x'])}, W* = {fs(tp2['W'])}; переходів: фаза 1 - {len(tp2['ph1']['tables']) - 1}, фаза 2 - {len(tp2['ph2']['tables']) - 1}")
    print("\nПеревірка перебором вершин (слайд 14): усі перетини пар стін, допустимі точки і W:")
    walls2 = [((-2, -3), Fr(-17), "2x1 + 3x2 ≥ 17"), ((1, 0), Fr(4), "x1 ≤ 4"), ((0, 1), Fr(8), "x2 ≤ 8"), ((-1, 0), Fr(0), "x1 ≥ 0"), ((0, -1), Fr(0), "x2 ≥ 0")]
    V2 = vertices_ineq(walls2)
    print(f"{'вершина':<14}{'активні стіни':<30}{'W = 3x1 + 8x2':>14}")
    for p in sorted(V2, key=lambda p: (p[1], p[0])):
        print(f"{fpt(p):<14}{', '.join(walls2[k][2] for k in sorted(V2[p])):<30}{fs(3*p[0] + 8*p[1]):>14}")
    bw2 = min(V2, key=lambda p: 3*p[0] + 8*p[1])
    print(f"Мінімум W = {fs(3*bw2[0] + 8*bw2[1])} у {fpt(bw2)}: {'збігається з двофазним методом ✓' if list(bw2) == list(tp2['x']) and 3*bw2[0] + 8*bw2[1] == tp2['W'] else 'НЕ збігається ✗'}")
    zr2 = tp2['ph2']['T'][-1]
    print(f"Кінцевий рядок −W: ({', '.join(fs(v) for v in zr2[:-1])} | {fs(zr2[-1])}); під небазисними s1, s2: ({fs(zr2[2])}; {fs(zr2[3])}) > 0 (оптимум єдиний), вільні члени ненульові.")
    y1, y2 = zr2[2], zr2[3]
    print(f"Двоїста задача (max 17y1 − 4y2 − 8y3, 2y1 − y2 ≤ 3, 3y1 − y3 ≤ 8, y ≥ 0): y = ({fs(y1)}; {fs(y2)}; 0) -> 2·{fs(y1)} − {fs(y2)} = {fs(2*y1 - y2)} (=3 ✓), 3·{fs(y1)} − 0 = {fs(3*y1)} (=8 ✓), "
          f"значення 17·{fs(y1)} − 4·{fs(y2)} = {fs(17*y1 - 4*y2)} = W* ✓")

    # ---------- П.9 графіки ----------
    print("\n" + SEP); print("П.9 Графіки")
    pts1 = [(float(p[0]), float(p[1])) for p in order]
    def region_plot(ax, pts, color="#cfeccf"):
        ax.add_patch(plt.Polygon(pts, closed=True, fc=color, ec="k", lw=1.6, alpha=0.7))
    # (1) область і лінії рівня
    fig, ax = plt.subplots(figsize=(9, 7.5))
    region_plot(ax, pts1)
    xs_ = np.linspace(-0.5, 7, 100)
    ax.axvline(3, color="tab:blue", ls="-", lw=1.2); ax.text(3.05, 6.4, "x₁ ≤ 3", color="tab:blue")
    ax.axhline(5, color="tab:orange", lw=1.2); ax.text(5.4, 5.08, "x₂ ≤ 5", color="tab:orange")
    ax.plot(xs_, (19 - 4*xs_)/3, color="tab:purple", lw=1.2); ax.text(3.85, 1.35, "4x₁ + 3x₂ ≤ 19", color="tab:purple", rotation=-37)
    for Zc, col in ((6, "0.55"), (13, "0.55"), (15, "0.55"), (17, "tab:red")):
        ax.plot(xs_, (Zc - 2*xs_)/3, ls="--", color=col, lw=1.1 if Zc != 17 else 1.8)
        if (Zc - 2*5.55)/3 > 0.3: ax.text(5.55, (Zc - 2*5.55)/3 + 0.15, f"Z = {Zc}", color=col, fontsize=9)
        else: ax.text(-0.45, (Zc - 2*(-0.45))/3 + 0.1, f"Z = {Zc}", color=col, fontsize=9)
    ax.plot(xs_, (0 - 2*xs_)/3, ls="--", color="0.55", lw=1.1)
    ax.annotate("", xy=(1.0, 1.5), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="k", lw=2)); ax.text(0.95, 1.65, "c = ∇Z = (2; 3)", fontsize=10)
    for p in order:
        z = 2*p[0] + 3*p[1]
        ax.plot(float(p[0]), float(p[1]), "o", color="tab:red" if p == best else "k", ms=9 if p == best else 6)
        ax.annotate(f"{fpt(p)}, Z = {fs(z)}", (float(p[0]), float(p[1])), textcoords="offset points", xytext=((14, 8) if p == best else ((8, -14) if p[0] > 0 else (8, 6))), fontsize=9)
    ax.plot(1, 5, "*", color="tab:red", ms=18, label="оптимум (1; 5), Z = 17")
    ax.text(1.2, 2.3, "Ω", fontsize=16, color="darkgreen")
    ax.set_xlim(-0.5, 7); ax.set_ylim(-0.5, 7); ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.grid(alpha=.3); ax.legend(loc="upper right")
    ax.set_title("Частина 1: область Ω, вершини зі значеннями Z, лінії рівня Z = const")
    fig.savefig("lr13_region.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    # (2) шляхи
    fig, ax = plt.subplots(figsize=(9, 7.5))
    region_plot(ax, pts1, "#e8f5e8")
    ax.plot(xs_, (17 - 2*xs_)/3, ls="--", color="0.6", lw=1)
    pd_ = [tuple(float(t) for t in p['x']) for p in dz['proto']]; pb_ = [tuple(float(t) for t in p['x']) for p in bl['proto']]
    def arrows(path, col, lw, off, lab):
        for i in range(len(path) - 1):
            ax.annotate("", xy=path[i+1], xytext=path[i], arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, shrinkA=4, shrinkB=4))
        ax.plot([], [], color=col, lw=lw, label=lab)
    arrows(pb_, "tab:blue", 2.5, 0, "Бленд: (0;0) → (3;0) → (3;7/3) → (1;5), Z = 0 → 6 → 13 → 17 (3 переходи)")
    arrows(pd_, "tab:red", 3.2, 0, "Данциг: (0;0) → (0;5) → (1;5), Z = 0 → 15 → 17 (2 переходи)")
    ax.plot(ro['traj'][:, 0], ro['traj'][:, 1], "go--", ms=9, mfc="none", lw=1.2, label="Розен (ЛР 12): той самий шлях, u = (3/2; 1/2)")
    for p in order:
        ax.plot(float(p[0]), float(p[1]), "ko", ms=6)
        ax.annotate(f"Z = {fs(2*p[0] + 3*p[1])}", (float(p[0]), float(p[1])), textcoords="offset points", xytext=(8, -14) if p[0] > 0 else (8, 6), fontsize=9)
    ax.plot(1, 5, "*", color="tab:red", ms=18)
    ax.set_xlim(-0.5, 5.2); ax.set_ylim(-0.5, 6.2); ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.grid(alpha=.3); ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title("Два правила — два шляхи — одна відповідь (і метод Розена іде по тих самих ребрах)")
    fig.savefig("lr13_paths.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    # (3) частина 2
    fig, ax = plt.subplots(figsize=(9, 7.5))
    pts2 = sorted([(float(p[0]), float(p[1])) for p in V2], key=lambda p: np.arctan2(p[1] - 6, p[0] - 2))
    region_plot(ax, pts2)
    ax.plot(xs_, (17 - 2*xs_)/3, color="tab:purple", lw=1.3); ax.text(4.75, 1.75, "2x₁ + 3x₂ ≥ 17", color="tab:purple", rotation=-27)
    ax.axvline(4, color="tab:blue", lw=1.3); ax.text(4.05, 0.3, "x₁ ≤ 4", color="tab:blue"); ax.axhline(8, color="tab:orange", lw=1.3); ax.text(5.4, 8.15, "x₂ ≤ 8", color="tab:orange")
    for Wc, col in ((36, "tab:red"), (136/3, "0.55"), (64, "0.55"), (76, "0.55")):
        ax.plot(xs_, (Wc - 3*xs_)/8, ls="--", color=col, lw=1.1 if Wc != 36 else 1.8); ax.text(5.2, (Wc - 3*5.2)/8 + 0.1, f"W = {Wc:.4g}", color=col, fontsize=8.5)
    ax.annotate("", xy=(0.9, 0.0), xytext=(2.1, 2.7), arrowprops=dict(arrowstyle="-|>", color="k", lw=2)); ax.text(2.2, 2.8, "−∇W: куди зменшується W", fontsize=9)
    ax.plot(0, 0, "x", color="gray", ms=10); ax.text(0.1, 0.2, "(0; 0) ∉ Ω: s₁ = −17", color="gray", fontsize=9)
    ax.annotate("", xy=(0, 17/3), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="tab:blue", lw=2.5, ls="--")); ax.text(0.15, 2.6, "фаза 1", color="tab:blue")
    ax.annotate("", xy=(4, 3), xytext=(0, 17/3), arrowprops=dict(arrowstyle="-|>", color="tab:red", lw=2.8)); ax.text(2.0, 4.6, "фаза 2", color="tab:red")
    for p in sorted(V2):
        offs = {(4, 8): (-105, 8), (4, 3): (12, -26), (0, 8): (10, 6)}.get((int(p[0]) if p[0].denominator == 1 else -1, int(p[1]) if p[1].denominator == 1 else -1), (10, -16))
        ax.plot(float(p[0]), float(p[1]), "ko", ms=6); ax.annotate(f"{fpt(p)}, W = {fs(3*p[0] + 8*p[1])}", (float(p[0]), float(p[1])), textcoords="offset points", xytext=offs, fontsize=9)
    ax.plot(4, 3, "*", color="tab:red", ms=18)
    ax.set_xlim(-0.5, 6.5); ax.set_ylim(-0.5, 9.5); ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.grid(alpha=.3)
    ax.set_title("Частина 2: Ω, вершини зі значеннями W, шлях двофазного методу")
    fig.savefig("lr13_part2.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    print("Збережено: lr13_region.png, lr13_paths.png, lr13_part2.png")

    open("tables.md", "w", encoding="utf-8").write("\n".join(f"<!--{k}-->\n{v}" for k, v in md.items()))


if __name__ == "__main__":
    main()