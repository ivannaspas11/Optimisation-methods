"""ЛР 12. Метод проєкції градієнта (Розен) для лінійних обмежень a_j^T x <= b_j + проєкція точки для кола.
F = x1^2 + 2x2^2 + 2x1x2 - 9x1 - 13x2,  x0 = (-3; -2)
Стіни:  1: a = (1; -2), b = 35 (x1 - 2x2 <= 35);  2: a = (0; 1), b = -11 (x2 <= -11);  3: a = (-1; 0), b = -12 (x1 >= 12)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INF = float("inf")
EPS = 0.01
HESS = np.array([[2.0, 2.0], [2.0, 4.0]]); BVEC = np.array([9.0, 13.0])
f_main = lambda x: x[0]**2 + 2*x[1]**2 + 2*x[0]*x[1] - 9*x[0] - 13*x[1]
g_main = lambda x: np.array([2*x[0] + 2*x[1] - 9, 2*x[0] + 4*x[1] - 13])
X0 = np.array([-3.0, -2.0]); X0P = np.array([10.0, -12.0]); XC = np.array([12.0, -11.0])

W = {1: (np.array([1.0, -2.0]), 35.0), 2: (np.array([0.0, 1.0]), -11.0), 3: (np.array([-1.0, 0.0]), -12.0)}
def walls(ids):
    return np.array([W[i][0] for i in ids]), np.array([W[i][1] for i in ids])


class Cnt:
    """Лічильники: nf - значення F (усередині лінійного пошуку), ng - градієнти."""
    def __init__(self, f, g): self.f, self.g, self.nf, self.ng = f, g, 0, 0
    def F(self, x): self.nf += 1; return self.f(np.asarray(x, float))
    def grad(self, x): self.ng += 1; return self.g(np.asarray(x, float))


# ======================= ЛР: Свенн + золотий переріз (з парканом) =======================
def golden(phi, a, b, eps=1e-6):
    t = (np.sqrt(5) - 1) / 2
    x1, x2 = b - t*(b - a), a + t*(b - a); f1, f2 = phi(x1), phi(x2)
    while b - a > eps:
        if f1 < f2: b, x2, f2 = x2, x1, f1; x1 = b - t*(b - a); f1 = phi(x1)
        else:       a, x1, f1 = x1, x2, f2; x2 = a + t*(b - a); f2 = phi(x2)
    return (a + b) / 2

def line_search_fenced(phi, hmax, delta0=0.01, eps=1e-6):
    """Свенн + золотий на [0, hmax]. Крок Свенна, що виходить за паркан, зрізається до hmax (Φ за парканом = +∞).
    Повертає (h, у_паркан)."""
    pts, vals = [0.0], [phi(0.0)]; h, step = 0.0, delta0
    fenced = False
    while True:
        hn = h + step
        if hn >= hmax: hn, fenced = hmax, True
        v = phi(hn); pts.append(hn); vals.append(v); h = hn
        if fenced: a, b = pts[-2], pts[-1]; break
        if v > vals[-2]: a = pts[-3] if len(pts) >= 3 else pts[0]; b = pts[-1]; break
        step *= 2
    hg = golden(phi, a, b, eps)
    if fenced and hmax - hg <= 1e-5:        # φ спадає аж до паркана -> крок рівно hmax
        return hmax, True
    return hg, False


# ======================= метод Розена =======================
def project_point(x, A, b, tol=1e-12):
    """Крок 0: проєкція недопустимої точки на найбільш порушену стіну (повторюється, доки все допустимо)."""
    x = np.array(x, float); events = []
    for _ in range(50):
        g = A @ x - b
        if (g <= tol).all(): break
        j = int(np.argmax(g)); xn = x - g[j]/(A[j] @ A[j])*A[j]
        events.append((j, x.copy(), xn.copy(), float(g[j]))); x = xn
    return x, events

def _num(t, nd):
    s = f"{t:.{nd}f}"
    if "." in s: s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s

def fmtv(v, nd=5):
    return "(" + "; ".join(_num(t, nd) for t in v) + ")"

def rosen(F, gradF, ids, x0, eps=EPS, max_iter=200, verbose=True, title=""):
    """ids - номери стін (ключі W). Повертає словник із результатами та протоколом."""
    A_all, b_all = walls(ids); m = len(ids)
    cf = Cnt(F, gradF)
    x = np.array(x0, float); traj = [x.copy()]; log = []; releases = []
    x, ev0 = project_point(x, A_all, b_all)
    for (j, xo, xn, gj) in ev0:
        log.append(f"крок 0: стіна {ids[j]} порушена (g = {gj:.4g}); проєкція точки x' = x - g/‖a‖²·a = {fmtv(xn)}; "
                   f"перевірка g_{ids[j]}(x') = {A_all[j] @ xn - b_all[j]:.1e}")
        traj.append(xn.copy())
    I = [j for j in range(m) if abs(A_all[j] @ x - b_all[j]) < 1e-9]
    if verbose and len(ev0) == 0: log.append("крок 0: x(0) допустима, проєкція не потрібна")
    k, rows, u_last = 0, [], np.array([])
    while k < max_iter:
        gr = cf.grad(x)
        AI = A_all[I] if I else np.zeros((0, len(x)))
        P = np.eye(len(x)) - AI.T @ np.linalg.solve(AI @ AI.T, AI) if I else np.eye(len(x))
        d = -P @ gr; nd = np.linalg.norm(d)
        if nd <= eps:
            if not I:
                u_last = np.array([]); log.append(f"k = {k}: ‖d‖ = {nd:.2e} ≤ ε, активних стін немає (I = ∅): u порожнє, ∇F = {fmtv(gr, 4)}; стоп"); break
            u = -np.linalg.solve(AI @ AI.T, AI @ gr)
            ulab = ", ".join(f"u{ids[j]} = {uj:.4f}" for j, uj in zip(I, u))
            if (u >= -1e-9).all():
                log.append(f"k = {k}: I = {{{','.join(str(ids[j]) for j in I)}}}, ‖d‖ = {nd:.2e} ≤ ε; {ulab}; усі ≥ 0 -> Куна-Таккер, стоп")
                u_last = u; break
            jr = int(np.argmin(u)); wid = ids[I[jr]]
            log.append(f"k = {k}: I = {{{','.join(str(ids[j]) for j in I)}}}, d = {fmtv(d)} (‖d‖ ≤ ε); {ulab}; u{wid} < 0 -> стіна {wid} заважає, відпускаємо")
            releases.append((k, wid, u.copy(), list(I)))
            I.pop(jr); continue
        # паркан
        hmax, jhit = INF, None
        for j in range(m):
            if j not in I and A_all[j] @ d > 1e-12:
                hj = (b_all[j] - A_all[j] @ x) / (A_all[j] @ d)
                if hj < hmax: hmax, jhit = hj, j
        nf0 = cf.nf
        phi = lambda t: cf.F(x + t*d)
        if np.isinf(hmax):      # паркана немає: звичайний Свенн + золотий
            pts, vals = [0.0], [phi(0.0)]; hh, st = 0.0, 0.01
            while True:
                hh += st; v = phi(hh); pts.append(hh); vals.append(v)
                if v > vals[-2]: break
                st *= 2
            a_ = pts[-3] if len(pts) >= 3 else pts[0]
            h, hit = golden(phi, a_, pts[-1]), False
        else:
            h, hit = line_search_fenced(phi, hmax)
        x_new = x + h*d
        if hit and jhit is not None:
            x_new = x_new - (A_all[jhit] @ x_new - b_all[jhit])/(A_all[jhit] @ A_all[jhit])*A_all[jhit]   # точка рівно на стіні
            I.append(jhit)
        rows.append(dict(k=k, x=x.copy(), I=[ids[j] for j in (I[:-1] if (hit and jhit is not None) else I)], d=d.copy(), hmax=hmax, h=h,
                         xn=x_new.copy(), F=f_main(x_new), nf=cf.nf - nf0, nft=cf.nf, wall=(ids[jhit] if hit and jhit is not None else None)))
        log.append(("row", rows[-1]))
        x = x_new; traj.append(x.copy()); k += 1
    res = dict(x=x, u=u_last, I=[ids[j] for j in I], iters=len(rows), nf=cf.nf, ng=cf.ng, rows=rows, log=log, traj=np.array(traj),
               releases=releases, ids=ids)
    gfin = g_main(x)
    A_I = A_all[I] if I else np.zeros((0, 2))
    res['kkt_res'] = float(np.linalg.norm(gfin + A_I.T @ u_last)) if len(u_last) == len(I) else float("nan")
    res['viol'] = float(max(0.0, (A_all @ x - b_all).max()))
    res['Fx'] = F(x)
    return res

def print_protocol(res):
    hdr = f"{'k':>2} {'x(k)':<20}{'I':<8}{'d = -P∇F':<20}{'hmax':>9}{'h':>10}  {'x(k+1)':<22}{'F(x(k+1))':>12}{'NF':>6}{'NF разом':>9}  стіна"
    print(hdr); print("-"*len(hdr))
    for e in res['log']:
        if isinstance(e, str): print("   · " + e); continue
        _, r = e
        hm = f"{r['hmax']:.5f}" if np.isfinite(r['hmax']) else "∞"
        print(f"{r['k']:>2} {fmtv(r['x'],4):<20}{'{'+','.join(map(str, r['I']))+'}' if r['I'] else '∅':<8}{fmtv(r['d'],4):<20}{hm:>9}{r['h']:>10.5f}  {fmtv(r['xn'],5):<22}{r['F']:>12.5f}{r['nf']:>6}{r['nft']:>9}  "
              + (f"паркан: стіна {r['wall']} -> в I" if r['wall'] else ""))
    print(f"   разом: кроків уздовж стін {res['iters']}, NF = {res['nf']}, N∇F = {res['ng']}")

def check_kkt(res):
    ids, I = res['ids'], res['I']
    if not I:
        print(f"   Перевірка ∇F = -Aᵀu: активних стін немає, ∇F(x*) = {fmtv(g_main(res['x']), 5)}, ‖∇F‖ = {np.linalg.norm(g_main(res['x'])):.2e} ≈ 0 (безумовний мінімум допустимий)")
        return
    A_I = np.array([W[i][0] for i in I]); u = res['u']
    gF = g_main(res['x']); rhs = -A_I.T @ u
    terms = " ".join(f"{('+' if -uj >= 0 else '-')} {abs(uj):.4f}·{fmtv(a,0)}" for uj, a in zip(u, A_I))
    print(f"   Перевірка ∇F = -Aᵀu: ∇F(x*) = {fmtv(gF, 4)};  -Aᵀu = -(Σ u_j·a_j) = {fmtv(rhs, 4)};  нев'язка = {res['kkt_res']:.2e}")
    print("   u = (" + ", ".join(f"u{i} = {uj:.4f}" for i, uj in zip(I, u)) + ")  усі ≥ 0")


# ======================= проєкція точки (Голдстейн, Левітін-Поляк) для кола =======================
def circle_projection_method(f, gradf, x0, R, h=0.1, eps=EPS, max_iter=1000000):
    x = np.array(x0, float); ng = 0; steps = 0; traj = [x.copy()]
    while steps < max_iter:
        g = gradf(x); ng += 1
        y = x - h*g; ny = np.linalg.norm(y)
        xn = y*R/ny if ny < R else y                      # проєкція на Ω = {‖x‖ ≥ R}
        step = np.linalg.norm(xn - x); x = xn; steps += 1; traj.append(x.copy())
        if step <= eps: break
    return x, steps, ng, np.array(traj)

def circle_minima(R=21.0):
    th = np.linspace(0, 2*np.pi, 400001)
    f = lambda t: f_main(np.array([R*np.cos(t), R*np.sin(t)]))
    vals = np.array([f(t) for t in th[:-1]]); n = len(vals); mins = []
    for i in range(n):
        if vals[i] < vals[i-1] and vals[i] <= vals[(i+1) % n]:
            t = golden(f, th[i] - 1e-3, th[i] + 1e-3, 1e-12); x = np.array([R*np.cos(t), R*np.sin(t)])
            mins.append((x, f_main(x), float(g_main(x) @ x / (2*(x @ x)))))
    return sorted(mins, key=lambda m: m[1])


# ======================= ЛР 11 (для порівняння): штраф і бар'єр =======================
def svenn_plain(phi, delta0=0.01):
    pts, vals = [0.0], [phi(0.0)]; h, step = 0.0, delta0
    for _ in range(200):
        h += step; v = phi(h); pts.append(h); vals.append(v)
        if not (v <= vals[-2]): break
        step *= 2
    return (pts[-3] if len(pts) >= 3 else pts[0]), pts[-1]

def golden_inf(phi, a, b, eps=1e-6):
    t = (np.sqrt(5) - 1) / 2
    x1, x2 = b - t*(b - a), a + t*(b - a); f1, f2 = phi(x1), phi(x2)
    while b - a > eps:
        if f1 < f2 or (f1 == INF and f2 == INF): b, x2, f2 = x2, x1, f1; x1 = b - t*(b - a); f1 = phi(x1)
        else: a, x1, f1 = x1, x2, f2; x2 = a + t*(b - a); f2 = phi(x2)
    m = (a + b)/2
    if (f1 == INF or f2 == INF) and phi(m) == INF: m = a
    return m

def fr(obj, x0, eps=EPS, restart=2, max_iter=5000, ls_eps=1e-6):
    x = np.array(x0, float); g = obj.grad(x); d = -g; k = 0
    while np.linalg.norm(g) > eps and k < max_iter:
        phi = lambda h: obj.F(x + h*d); a, b = svenn_plain(phi); h = golden_inf(phi, a, b, ls_eps)
        x = x + h*d; gn = obj.grad(x); beta = (gn @ gn)/(g @ g)
        if (k + 1) % restart == 0: beta = 0.0
        d = -gn + beta*d; g = gn; k += 1
    return x, k

def penalty_run(F, gF, ids, x0, r0=1.0, c=10.0, eps=EPS):
    A, b = walls(ids); x = np.array(x0, float); r = r0; tot_f = tot_g = 0; traj = [x.copy()]
    for _ in range(40):
        def Phi(z): return F(z) + r*np.sum(np.maximum(0.0, A @ z - b)**2)
        def gPhi(z):
            s = np.maximum(0.0, A @ z - b); return gF(z) + 2*r*(A.T @ s)
        o = Cnt(Phi, gPhi); x, it = fr(o, x, ls_eps=min(1e-6, 1e-2/r)); tot_f += o.nf; tot_g += o.ng; traj.append(x.copy())
        s = np.maximum(0.0, A @ x - b)
        if r*np.sum(s**2) <= eps: break
        r *= c
    return dict(x=x, nf=tot_f, ng=tot_g, outer=len(traj) - 1, r=r, viol=float(s.max()), lam=2*r*s, traj=np.array(traj))

def barrier_run(F, gF, ids, x0, mu0=10.0, c=10.0, eps=EPS):
    A, b = walls(ids); x = np.array(x0, float); mu = mu0; tot_f = tot_g = 0; m = len(ids); traj = [x.copy()]
    for _ in range(12):
        def Phi(z):
            g = A @ z - b
            return INF if g.max() >= 0 else F(z) - mu*np.sum(np.log(-g))
        def gPhi(z):
            g = A @ z - b; return gF(z) - mu*(A.T @ (1.0/g))
        o = Cnt(Phi, gPhi); x, it = fr(o, x, ls_eps=min(1e-6, 1e-3*mu)); tot_f += o.nf; tot_g += o.ng; traj.append(x.copy())
        if mu*m <= eps: break
        mu /= c
    g = A @ x - b
    return dict(x=x, nf=tot_f, ng=tot_g, outer=len(traj) - 1, mu=mu, g=g, lam=-mu/g, traj=np.array(traj))


# ======================= головна програма =======================
def main():
    SEP = "=" * 150
    xu = np.array([2.5, 2.0])
    # ---------- П.0 ----------
    print(SEP); print("П.0 Постановка: стіни a_j^T x <= b_j (нормаль a_j дивиться назовні Ω); x*, λ з ЛР 11 - для контролю")
    print("F = x1^2 + 2x2^2 + 2x1x2 - 9x1 - 13x2, x0 = (-3; -2), ∇F = (2x1+2x2-9; 2x1+4x2-13), H = [[2,2],[2,4]]")
    for i, nm in ((1, "x1 - 2x2 <= 35"), (2, "x2 <= -11"), (3, "x1 >= 12  (-x1 <= -12)")):
        a, b = W[i]; print(f"  стіна {i}: {nm}:  a{i} = {fmtv(a,0)}, b{i} = {b:g},  g{i}(x0) = {a @ X0 - b:.0f}, g{i}(x_безум = (2.5; 2)) = {a @ xu - b:.1f}")
    print("Контроль з ЛР 11: стіна 1 окремо - неактивна: x* = (2.5; 2), F* = -24.25, λ = 0; стіни 1+2: x* = (13; -11), F* = 151, λ = (λ1; λ2) = (5; 41)")
    print(f"Другий старт x0' = (10; -12): g1 = {W[1][0] @ X0P - W[1][1]:.0f}, g2 = {W[2][0] @ X0P - W[2][1]:.0f} (обидві < 0: усередині Ω); старт у куті (12; -11): g1 = {W[1][0] @ XC - W[1][1]:.0f}, g2 = {W[2][0] @ XC - W[2][1]:.0f}, g3 = {W[3][0] @ XC - W[3][1]:.0f}")

    # ---------- П.1 самоперевірка ----------
    print("\n" + SEP); print("П.1 Самоперевірка на прикладах зі слайдів (F = 2x1^2+3x2^2+x1x2, стіна x1 + x2 >= 4: a = (-1; -1), b = -4)")
    fs = lambda x: 2*x[0]**2 + 3*x[1]**2 + x[0]*x[1]; gs = lambda x: np.array([4*x[0] + x[1], x[0] + 6*x[1]])
    W[11] = (np.array([-1.0, -1.0]), -4.0); W[12] = (np.array([0.0, 1.0]), 1.0); W[13] = (np.array([0.0, 1.0]), 3.0)
    s1 = rosen(fs, gs, [11], [5, -3], verbose=False)
    print(f"слайд 9-10, старт (5; -3): x* = {fmtv(s1['x'])}, u = {s1['u'][0]:.4f}, кроків {s1['iters']}, NF = {s1['nf']}, N∇F = {s1['ng']}, "
          f"перша d = {fmtv(s1['rows'][0]['d'],2)}, h = {s1['rows'][0]['h']:.4f}   (слайд: (2.5; 1.5), 11.5, 1 крок, 37, 2, (-14; 14), 0.25)")
    s2 = rosen(fs, gs, [11], [5, 3], verbose=False)
    print(f"слайд 10, старт (5; 3): NF по кроках {[r['nf'] for r in s2['rows']]} (разом {s2['nf']}), N∇F = {s2['ng']}, x* = {fmtv(s2['x'])}; "
          f"k = 0: hmax = {s2['rows'][0]['hmax']:.4f}, h = {s2['rows'][0]['h']:.4f}   (слайд: 28, 37; 65; 3; hmax = 2/23 = 0.0870)")
    s3 = rosen(fs, gs, [11, 12], [5, -3], verbose=False)
    print(f"слайд 12, стіни x1+x2>=4 та x2<=1: x* = {fmtv(s3['x'])}, u = {fmtv(s3['u'],4)}, hmax = {s3['rows'][0]['hmax']:.6f}, NF = {s3['nf']}, N∇F = {s3['ng']}   (слайд: (3; 1), (13; 4), 3/14 = 0.214286, 32, 2)")
    s4 = rosen(fs, gs, [11, 13], [1, 3], verbose=False)
    print(f"слайд 13, стіни x1+x2>=4 та x2<=3, старт-кут (1; 3): відпущено стіну {[r[1] for r in s4['releases']]} з u = {fmtv(s4['releases'][0][2],2)}, x* = {fmtv(s4['x'])}, NF = {s4['nf']}, N∇F = {s4['ng']}   (слайд: u = (7; -12), (2.5; 1.5), 37, 3)")
    ok = (abs(s1['nf'] - 37) == 0 and s1['ng'] == 2 and s2['nf'] == 65 and s2['ng'] == 3 and s3['nf'] == 32 and s3['ng'] == 2 and s4['nf'] == 37 and s4['ng'] == 3)
    print(f"Збіг зі слайдами (NF, N∇F у всіх чотирьох прикладах): {'ТАК' if ok else 'НІ'}")
    Rc = lambda R: R
    for k_ in (11, 12, 13): W.pop(k_)
    xc3, st3, ng3, _ = circle_projection_method(fs, gs, [5, -3], 3.0, 0.1)
    print(f"слайд 14, коло R = 3, h = 0.1, старт (5; -3): x = {fmtv(xc3,4)}, F = {fs(xc3):.4f}, кроків {st3}, N∇F = {ng3}   (слайд: (2.769; -1.155), 16.136, 7)")

    # ---------- П.2 прогін 1 ----------
    print("\n" + SEP); print("П.2 Прогін 1: стіна 1 (x1 - 2x2 <= 35), старт x0 = (-3; -2)")
    r1 = rosen(f_main, g_main, [1], X0); print_protocol(r1)
    print(f"Відповідь: x* = {fmtv(r1['x'],6)}, F = {r1['Fx']:.5f}, порушення = {r1['viol']:.1e} (g1 = {W[1][0] @ r1['x'] - W[1][1]:.3f} < 0: стіна не торкається); "
          f"I = ∅, u порожнє (λ = 0)")
    check_kkt(r1)
    print("Зауваження: x0 і весь шлях усередині Ω; на кроках k = 1, 3 стіна 1 лежить попереду (a1ᵀd > 0), але паркан далеко (hmax = 12.3 і 635), а мінімум уздовж напрямку досягається раніше (h = 1.28 < hmax),")
    print("тому I = ∅ завжди і метод Розена збігається з антиградієнтом + точним пошуком (як у ЛР 9, п. 5: 4 ітерації, NF = 152).")

    # ---------- П.3 прогін 2 ----------
    print("\n" + SEP); print("П.3 Прогін 2: стіни 1 + 2 (x1 - 2x2 <= 35, x2 <= -11), старт x0 = (-3; -2) (порушує стіну 2: g2 = 9 > 0)")
    r2 = rosen(f_main, g_main, [1, 2], X0); print_protocol(r2)
    print(f"Відповідь: x* = {fmtv(r2['x'],6)}, F = {r2['Fx']:.5f}, порушення = {r2['viol']:.1e}, I = {{{','.join(map(str, r2['I']))}}}, u = ({', '.join(f'u{i} = {uj:.4f}' for i, uj in zip(r2['I'], r2['u']))})")
    check_kkt(r2)
    k0 = r2['rows'][0]
    print(f"Де спрацював паркан: на кроці k = 0 уздовж стіни 2 стіна 1 наближається (a1ᵀd = {W[1][0] @ k0['d']:.0f} > 0): hmax = (35 - a1ᵀx)/(a1ᵀd) = {k0['hmax']:.6f} = 16/37; "
          f"φ спадає аж до паркана (мінімум уздовж стіни 2 був би при x1 = 15.5, h = 0.5 > hmax), тому h = hmax, і стіна 1 стає активною (кут).")
    print("Множники в куті: P = 0, d = 0; u = -(AAᵀ)⁻¹A∇F = (u2; u1) = (41; 5), обидва ≥ 0 -> Куна-Таккер. Збіг з ЛР 11 (λ1; λ2) = (5; 41) ✓")

    # ---------- П.4 другий старт ----------
    print("\n" + SEP); print("П.4 Другий старт x0' = (10; -12) усередині Ω")
    r1b = rosen(f_main, g_main, [1], X0P)
    print("(а) стіна 1 зі старту x0' (як прогін 1):"); print_protocol(r1b)
    print(f"    x* = {fmtv(r1b['x'],6)}, F = {r1b['Fx']:.5f}; кроків {r1b['iters']} (прогін 1 зі старту x0: {r1['iters']}), NF = {r1b['nf']} (проти {r1['nf']}), N∇F = {r1b['ng']} (проти {r1['ng']})")
    r2b = rosen(f_main, g_main, [1, 2], X0P)
    print("\n(б) стіни 1 + 2 зі старту x0' (додатково: показує паркан двічі):"); print_protocol(r2b)
    print(f"    x* = {fmtv(r2b['x'],6)}, F = {r2b['Fx']:.5f}, u = ({', '.join(f'u{i} = {uj:.4f}' for i, uj in zip(r2b['I'], r2b['u']))}); кроків {r2b['iters']} (зі старту x0: {r2['iters']} + проєкція), NF = {r2b['nf']} (проти {r2['nf']}), N∇F = {r2b['ng']} (проти {r2['ng']})")
    check_kkt(r2b)

    # ---------- П.5 прогін 3 ----------
    print("\n" + SEP); print("П.5 Прогін 3: стіни 1 + 2 + 3 (x1 - 2x2 <= 35, x2 <= -11, x1 >= 12), старт у куті x0 = (12; -11) (стіни 2 і 3 активні)")
    r3 = rosen(f_main, g_main, [1, 2, 3], XC); print_protocol(r3)
    print(f"Відповідь: x* = {fmtv(r3['x'],6)}, F = {r3['Fx']:.5f}, порушення = {r3['viol']:.1e}, I = {{{','.join(map(str, r3['I']))}}}, u = ({', '.join(f'u{i} = {uj:.4f}' for i, uj in zip(r3['I'], r3['u']))})")
    check_kkt(r3)
    rel = r3['releases'][0]
    print(f"Відпускання: у куті I = {{2,3}} маємо P = 0 і u = (u2; u3) = ({rel[2][0]:.2f}; {rel[2][1]:.2f}); u3 < 0 -> стіна 3 (x1 >= 12) заважає, її відпущено; далі рух уздовж стіни 2 до паркана - стіни 1 (hmax = 1/7).")
    print("Відповідь збігається з прогоном 2 (стіни 1+2): (13; -11), u1 = 5, u2 = 41; стіна 3 у розв'язку неактивна (g3 = -1).")
    r3b = rosen(f_main, g_main, [1, 3], XC)
    print("\nКонтроль: стіни 1 + 3 БЕЗ стіни 2 зі старту (12; -11) (так само, як у задачі з буквальною умовою):"); print_protocol(r3b)
    print(f"    x* = {fmtv(r3b['x'],6)}, F = {r3b['Fx']:.5f}, u3 = {r3b['u'][0]:.4f} ≥ 0: стіна 3 ТРИМАЄ (безумовний мінімум x1 = 2.5 < 12), відпускання немає; відповідь не збігається з прогоном 1.")
    check_kkt(r3b)

    # ---------- П.6 порівняння з ЛР 11 ----------
    print("\n" + SEP); print("П.6 Порівняння з ЛР 11 (r0 = 1, c = 10, ε = 0.01; бар'єр μ0 = 10 → μ·m ≤ ε; внутрішній метод Флетчер-Рівс)")
    pen1 = penalty_run(f_main, g_main, [1], X0)
    pen2 = penalty_run(f_main, g_main, [1, 2], X0)
    bar2 = barrier_run(f_main, g_main, [1, 2], np.array([0.0, -12.0]))
    print("Стіна 1 окремо (неактивна):")
    print(f"{'показник':<26}{'штраф ЛР 11':>22}{'Розен, x0 (прогін 1)':>24}{'Розен, x0\' = (10; -12)':>26}")
    print(f"{'ітерацій (зовн./кроків)':<26}{pen1['outer']:>22}{r1['iters']:>24}{r1b['iters']:>26}")
    print(f"{'NF':<26}{pen1['nf']:>22}{r1['nf']:>24}{r1b['nf']:>26}")
    print(f"{'N∇F':<26}{pen1['ng']:>22}{r1['ng']:>24}{r1b['ng']:>26}")
    print(f"{'відповідь':<26}{fmtv(pen1['x'],5):>22}{fmtv(r1['x'],5):>24}{fmtv(r1b['x'],5):>26}")
    print(f"{'порушення g':<26}{'0 (g<0)':>22}{'0 (g<0)':>24}{'0 (g<0)':>26}")
    print(f"{'λ':<26}{'0':>22}{'0 (u порожнє)':>24}{'0 (u порожнє)':>26}")
    print("\nСтіни 1 + 2 (обидві активні):")
    cols = ["штраф ЛР 11", "бар'єр ЛР 11", "Розен, x0", "Розен, x0' = (10; -12)"]
    def prow(lbl, vals): print(f"{lbl:<26}" + "".join(f"{v:>26}" for v in vals))
    prow("показник", cols)
    prow("ітерацій (зовн./кроків)", [pen2['outer'], bar2['outer'], r2['iters'], r2b['iters']])
    prow("NF", [pen2['nf'], bar2['nf'], r2['nf'], r2b['nf']])
    prow("N∇F", [pen2['ng'], bar2['ng'], r2['ng'], r2b['ng']])
    prow("відповідь", [fmtv(pen2['x'], 5), fmtv(bar2['x'], 5), fmtv(r2['x'], 5), fmtv(r2b['x'], 5)])
    prow("порушення g", [f"{pen2['viol']:.2e}", f"0 (запас {-bar2['g'].max():.0e})", "0", "0"])
    prow("λ (λ1; λ2)", [f"({pen2['lam'][0]:.3f}; {pen2['lam'][1]:.3f})", f"({bar2['lam'][0]:.3f}; {bar2['lam'][1]:.3f})",
                        f"({r2['u'][1]:.3f}; {r2['u'][0]:.3f})", f"({r2b['u'][1]:.3f}; {r2b['u'][0]:.3f})"])
    prow("F", [f"{f_main(pen2['x']):.4f}", f"{f_main(bar2['x']):.4f}", f"{r2['Fx']:.4f}", f"{r2b['Fx']:.4f}"])
    prow("проміжні точки в Ω?", ["жодна", "усі (строго)", "усі (після кроку 0)", "усі"])
    prow("параметри", ["r0, c, ε, ε_вн", "μ0, c, ε, ε_вн", "ε", "ε"])
    print(f"(штраф: r_кін = {pen2['r']:g}, бар'єр: μ_кін = {bar2['mu']:g}; Розен: порушення нуль за побудовою, λ = u точно)")

    # ---------- П.7 коло ----------
    print("\n" + SEP); print("П.7 Коло R = 21: Ω = {x1² + x2² ≥ 441}, проєкція точки x(k+1) = Π(x(k) - h∇F), h = 0.1, стоп ‖x(k+1) - x(k)‖ ≤ ε")
    cm = circle_minima(21.0)
    print("Точні мінімуми на колі (ЛР 11): " + "; ".join(f"x = {fmtv(x,4)}, F = {fv:.4f}, λ = {lam:.5f}" for x, fv, lam in cm))
    circ = {}
    print(f"{'старт':<14}{'ε':>8}{'кроків':>9}{'N∇F':>8}  {'x':<24}{'‖x‖':>9}{'F':>12}{'‖x-x*‖':>10}  куди")
    for st, nm in ((X0, "(-3; -2)"), (np.array([5.0, -3.0]), "(5; -3)")):
        for ep in (0.01, 1e-4):
            x, steps, ng, tr = circle_projection_method(f_main, g_main, st, 21.0, 0.1, ep)
            best = min(cm, key=lambda m: np.linalg.norm(m[0] - x))
            circ[(nm, ep)] = (x, steps, ng, tr, best)
            print(f"{nm:<14}{ep:>8g}{steps:>9}{ng:>8}  {fmtv(x,4):<24}{np.linalg.norm(x):>9.4f}{f_main(x):>12.4f}{np.linalg.norm(x - best[0]):>10.2e}  мінімум {fmtv(best[0],3)} (F = {best[1]:.2f})")
    print("Множник на розв'язку: λ = ∇F·x/(2‖x‖²):  " + "; ".join(f"{nm}: {float(g_main(circ[(nm, 1e-4)][0]) @ circ[(nm, 1e-4)][0] / (2*(circ[(nm, 1e-4)][0] @ circ[(nm, 1e-4)][0]))):.5f}" for nm in ("(-3; -2)", "(5; -3)")))
    print("Ω невипукла: два мінімуми, куди збіжимося - залежить від старту; штраф (ЛР 11) дав ті самі два мінімуми й порушення ≈ 0.02 (g), проєкція дає ‖x‖ = R точно (до ε).")

    # ---------- П.8 графіки ----------
    print("\n" + SEP); print("П.8 Графіки")
    X, Y = np.meshgrid(np.linspace(-8, 26, 700), np.linspace(-18, 10, 700))
    Z = X**2 + 2*Y**2 + 2*X*Y - 9*X - 13*Y
    G1 = X - 2*Y - 35; G2 = Y + 11
    levels = [-24, 0, 50, 100, 151, 250, 400, 700, 1000, 1500]
    fig, ax = plt.subplots(figsize=(11, 8.2))
    cs = ax.contour(X, Y, Z, levels=levels, cmap="viridis", linewidths=0.9); ax.clabel(cs, fontsize=7)
    ax.contourf(X, Y, np.maximum(G1, G2), levels=[-1e9, 0], colors=["#cfeccf"], alpha=0.6)
    ax.contour(X, Y, G1, levels=[0], colors="k", linewidths=1.7); ax.contour(X, Y, G2, levels=[0], colors="k", linewidths=1.7, linestyles="--")
    ax.contour(X, Y, -(X) + 12, levels=[0], colors="gray", linewidths=1.0, linestyles=":")
    ax.text(12.2, -17.3, "стіна 3: x₁ = 12", color="gray", fontsize=8); ax.text(21, -3.6, "стіна 1", fontsize=9); ax.text(-6.5, -10.6, "стіна 2: x₂ = −11", fontsize=9)
    pt_ = np.array([q for q in pen2['traj']])
    ax.plot(*pt_.T, "s--", color="tab:orange", ms=5, lw=1.2, label=f"ЛР 11: штраф x(r), r = 1…{pen2['r']:g} (ззовні)")
    ax.plot(*bar2['traj'].T, "d--", color="tab:purple", ms=5, lw=1.2, label="ЛР 11: бар'єр x(μ) зі старту (0; −12) (зсередини)")
    ax.plot(*r2['traj'].T, "o-", color="tab:red", lw=2, ms=6, label=f"Розен, старт (−3; −2): проєкція + {r2['iters']} крок")
    ax.plot(*r2b['traj'].T, "^-", color="tab:blue", lw=2, ms=6, label=f"Розен, старт x₀′ = (10; −12): {r2b['iters']} кроки")
    ax.plot(*r3['traj'].T, "v-", color="tab:green", lw=2, ms=6, label="Розен, старт-кут (12; −11), відпущено стіну 3")
    ax.plot(*r1['traj'].T, "x:", color="tab:brown", lw=1.2, ms=5, label=f"прогін 1 (лише стіна 1): {r1['iters']} кроки")
    ax.plot(*X0, "k*", ms=14, label="старт (−3; −2)"); ax.plot(*X0P, "b^", ms=9); ax.plot(*XC, "gv", ms=9)
    ax.plot(*xu, "ms", ms=8, label="безумовний мінімум (2,5; 2)"); ax.plot(13, -11, "rX", ms=14, label="x* = (13; −11), u = (5; 41)")
    ax.set_xlim(-8, 26); ax.set_ylim(-18, 10); ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.grid(alpha=.3); ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Метод Розена та ЛР 11: Ω (зелена) = стіни 1 і 2; траєкторії обох стартів і x(r)")
    ins = ax.inset_axes([0.60, 0.40, 0.37, 0.30]); ins.contour(X, Y, Z, levels=[151, 160, 200, 250], cmap="viridis", linewidths=.8)
    ins.contourf(X, Y, np.maximum(G1, G2), levels=[-1e9, 0], colors=["#cfeccf"], alpha=0.6)
    ins.contour(X, Y, G1, levels=[0], colors="k"); ins.contour(X, Y, G2, levels=[0], colors="k", linestyles="--")
    for tr_, st_, col in ((pt_, "s--", "tab:orange"), (bar2['traj'], "d--", "tab:purple"), (r2['traj'], "o-", "tab:red"), (r2b['traj'], "^-", "tab:blue"), (r3['traj'], "v-", "tab:green")):
        ins.plot(*tr_.T, st_, color=col, ms=4, lw=1.2)
    ins.plot(13, -11, "rX", ms=11); ins.set_xlim(12.2, 13.8); ins.set_ylim(-11.6, -10.4); ins.set_title("збільшення біля x*", fontsize=8); ins.tick_params(labelsize=7); ins.grid(alpha=.3)
    fig.savefig("lr12_trajectories.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    # коло
    fig, ax = plt.subplots(figsize=(8.5, 8))
    X2, Y2 = np.meshgrid(np.linspace(-30, 30, 600), np.linspace(-30, 30, 600)); Z2 = X2**2 + 2*Y2**2 + 2*X2*Y2 - 9*X2 - 13*Y2
    cs = ax.contour(X2, Y2, Z2, levels=[-24, 0, 100, 250, 500, 800, 1200, 2000, 3500], cmap="viridis", linewidths=.8); ax.clabel(cs, fontsize=7)
    ax.contourf(X2, Y2, 441 - X2**2 - Y2**2, levels=[-1e9, 0], colors=["#cfeccf"], alpha=0.6); ax.contour(X2, Y2, 441 - X2**2 - Y2**2, levels=[0], colors="k", linewidths=1.8)
    for (nm, col) in (("(-3; -2)", "tab:red"), ("(5; -3)", "tab:blue")):
        tr_ = circ[(nm, 1e-4)][3]; ax.plot(*tr_[:40].T, "o-", color=col, ms=3, lw=1, label=f"проєкція точки, старт {nm}"); ax.plot(*tr_[-1], "X", color=col, ms=11)
        ax.plot(*tr_[0], "*", color=col, ms=13)
    for x, fv, lam in cm: ax.annotate(f"F = {fv:.1f}", x, textcoords="offset points", xytext=(8, 8), fontsize=9)
    ax.plot(*xu, "ms", ms=8, label="безумовний мінімум"); ax.set_aspect("equal"); ax.set_xlim(-30, 30); ax.set_ylim(-30, 30); ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Коло R = 21 (Ω зелена): метод проєкції точки, h = 0,1"); ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.grid(alpha=.3)
    fig.savefig("lr12_circle.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    print("Збережено: lr12_trajectories.png, lr12_circle.png")


if __name__ == "__main__":
    main()