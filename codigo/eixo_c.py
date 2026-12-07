"""Eixo C: rastreamento de trajetórias.

C1  Newton ponto a ponto: iterações, erro, trocas de ramo e falhas
C2  formulação como EDO, J theta' = x_d'(t), com Euler e RK4 (slide 14)
C3  alcance crítico: sistema aumentado x bissecção do TC1 x fórmula fechada
C4  esforço articular pela regra de Simpson composta (TC4)
C5  propagação da resolução dos encoders e da tolerância eps
C6  pontos de passagem: fenômeno de Runge (TC3) e nós de Chebyshev

Trajetórias (o punho w = (x - L3 cos phi, y - L3 sen phi) decide o alcance):
T1      circunferência no meio do espaço de trabalho, cruzando y = 0
T2(d)   circunferência do punho tangente por dentro à fronteira ||w|| = 1,8,
        a uma distância d dela (d = 0: encosta na fronteira em t = 0,5)
T3      reta que sai do espaço de trabalho (punho de (0,6; 0,4) a (2,0; 0,4))

Rode com:  python codigo/eixo_c.py   (grava saida_eixo_c.txt)
"""
import math
import time

import numpy as np
import matplotlib.pyplot as plt

from metodos import (newton_sistema, resolve_lu, norma_inf, norma_inf_matriz, estima_ordem,
                     minimos_quadrados, euler_traj, rk4_traj, simpson,
                     diferencas_divididas, avalia_newton, nos_chebyshev, PivoNulo)
from robo import (F, jacobiana, cinematica_direta, ik_analitica, punho,
                  alcancavel, erro_angular, kappa2, pontos_do_braco, embrulha, L_NOM)
from util import grava_saida, titulo, salva, br, cien, VIRGULA
import zeros_tc1 as z

grava_saida("saida_eixo_c.txt")
EPS_N, KMAX = 1e-10, 50
L3 = L_NOM[2]
R_EXT = L_NOM[0] + L_NOM[1]          # 1,8 m
R_INT = abs(L_NOM[0] - L_NOM[1])     # 0,2 m
tex = {}


# ------------------------------------------------------------ trajetórias
class Traj:
    def __init__(self, nome, xd, dxd):
        self.nome, self.xd, self.dxd = nome, xd, dxd


def t1_circulo():
    def xd(t):
        a = 2 * math.pi * t
        return np.array([1.3 + 0.4 * math.cos(a), 0.3 + 0.4 * math.sin(a), 0.25 * math.sin(a)])

    def dxd(t):
        a = 2 * math.pi * t
        return np.array([-0.8 * math.pi * math.sin(a), 0.8 * math.pi * math.cos(a),
                         0.5 * math.pi * math.cos(a)])
    return Traj("T1", xd, dxd)


def t2_tangente(delta, beta=math.pi / 6, rho=0.5):
    u = np.array([math.cos(beta), math.sin(beta)])
    c = (R_EXT - delta - rho) * u

    def xd(t):
        a = beta + math.pi + 2 * math.pi * t
        w = c + rho * np.array([math.cos(a), math.sin(a)])
        return np.array([w[0] + L3 * u[0], w[1] + L3 * u[1], beta])

    def dxd(t):
        a = beta + math.pi + 2 * math.pi * t
        return np.array([-2 * math.pi * rho * math.sin(a), 2 * math.pi * rho * math.cos(a), 0.0])
    return Traj("T2(d=%g)" % delta, xd, dxd)


def t3_reta():
    def xd(t):
        return np.array([1.1 + 1.4 * t, 0.4, 0.0])

    def dxd(t):
        return np.array([1.4, 0.0, 0.0])
    return Traj("T3", xd, dxd)


def ramo_de(theta):
    return +1 if math.sin(theta[1]) > 0 else -1


def t_estrela_formula(w0, d, R):
    """Raiz positiva de ||w0 + t d||^2 = R^2 pela forma que evita
    cancelamento: q = -(b + sqrt(disc))/2 e t = c/q."""
    a, b, c = d @ d, 2 * w0 @ d, w0 @ w0 - R * R
    q = -(b + math.copysign(math.sqrt(b * b - 4 * a * c), b)) / 2
    return max(q / a, c / q)


T1 = t1_circulo()
T3 = t3_reta()
T_EST = t_estrela_formula(np.array([0.6, 0.4]), np.array([1.4, 0.0]), R_EXT)

# ======================================================================
titulo("C1. Newton ponto a ponto (N = 200 pontos, chute = solucao anterior, eps = 1e-10, kmax = 50)")
print("O primeiro ponto parte da solucao analitica do ramo +1 (robo comeca numa pose conhecida).")
print("Se um ponto falha, o robo fica parado na ultima solucao boa, que vira o chute do proximo.")
print("t* de T3 pela formula: %.12f" % T_EST)


def newton_ponto_a_ponto(traj, N=200, ramo0=+1, pivotar=True):
    ts = np.linspace(0.0, 1.0, N + 1)
    bom = ik_analitica(traj.xd(0.0), ramo0)
    regs = []
    for t in ts:
        pd = traj.xd(t)
        x, hist, motivo, info = newton_sistema(lambda th: F(th, pd), jacobiana, bom,
                                               EPS_N, KMAX, pivotar=pivotar)
        conv = norma_inf(F(x, pd)) < 1e-9
        alc, r = alcancavel(pd)
        reg = dict(t=t, it=info["iteracoes"], conv=conv, motivo=motivo, alc=alc, r=r,
                   theta=x.copy(), res=norma_inf(F(x, pd)))
        if conv:
            reg["ramo"] = ramo_de(x)
            ta = ik_analitica(pd, reg["ramo"])
            reg["erro"] = erro_angular(x, ta) if ta is not None else math.nan
            reg["kappa"] = kappa2(jacobiana(x))
            bom = x
        regs.append(reg)
    return regs


def resume(regs):
    conv = [r for r in regs if r["conv"]]
    its = [r["it"] for r in conv]
    trocas = sum(1 for a, b in zip(conv[:-1], conv[1:]) if a["ramo"] != b["ramo"])
    falsas = sum(1 for r in regs if r["alc"] and not r["conv"])
    fora = sum(1 for r in regs if not r["alc"])
    fora_conv = sum(1 for r in regs if not r["alc"] and r["conv"])
    erros = [r["erro"] for r in conv if not math.isnan(r["erro"])]
    return dict(n=len(regs), it_med=np.mean(its), it_max=max(its), trocas=trocas, falsas=falsas,
                fora=fora, fora_conv=fora_conv, erro=max(erros), kappa=max(r["kappa"] for r in conv),
                t2min=min(abs(math.sin(r["theta"][1])) for r in conv))


CASOS_C1 = [("T1 (circulo interno)", T1), ("T2, d = 1e-2", t2_tangente(1e-2)),
            ("T2, d = 1e-4", t2_tangente(1e-4)), ("T2, d = 0", t2_tangente(0.0)),
            ("T3 (reta que sai)", T3)]
regs_c1 = {}
linhas = []
print("\n  trajetoria             it.media  it.max  trocas  falhas(alcanc.)  pontos fora  fora 'convergidos'"
      "  max erro (rad)  max kappa2   min|sen t2|")
for nome, tr in CASOS_C1:
    regs = newton_ponto_a_ponto(tr)
    regs_c1[nome] = regs
    s = resume(regs)
    print("  %-22s %6.2f   %5d   %5d   %8d          %6d        %6d            %.2e      %.2e   %.2e"
          % (nome, s["it_med"], s["it_max"], s["trocas"], s["falsas"], s["fora"], s["fora_conv"],
             s["erro"], s["kappa"], s["t2min"]))
    linhas.append(r"%s & %s & %d & %d & %d & %d & $%s$ & $%s$ \\" % (
        nome, br(s["it_med"], 2), s["it_max"], s["trocas"], s["falsas"], s["fora"],
        cien(s["erro"]), cien(s["kappa"])))
tex["C1"] = linhas

print("\nDetalhe de T2, d = 0, perto de t = 0,5 (encosta na fronteira):")
for r in regs_c1["T2, d = 0"]:
    if 0.48 <= r["t"] <= 0.52:
        print("   t = %.3f  it = %2d  motivo = %-8s  theta2 = % .3e  ramo = %s  ||F|| = %.1e"
              % (r["t"], r["it"], r["motivo"], r["theta"][1], r.get("ramo", "-"), r["res"]))
print("\nDetalhe de T3 em volta de t* = %.4f:" % T_EST)
for r in regs_c1["T3 (reta que sai)"]:
    if 0.80 <= r["t"] <= 0.85:
        print("   t = %.3f  ||w|| = %.4f  alcancavel = %-5s  it = %2d  motivo = %-17s  ||F|| = %.2e  theta2 = % .3e"
              % (r["t"], r["r"], r["alc"], r["it"], r["motivo"], r["res"], r["theta"][1]))
ult = [r for r in regs_c1["T3 (reta que sai)"] if r["conv"]][-1]
print("   ultimo ponto resolvido: t = %.3f (||w|| = %.5f); primeiro ponto fora: t = %.3f"
      % (ult["t"], ult["r"], min(r["t"] for r in regs_c1["T3 (reta que sai)"] if not r["alc"])))

print("\nLU sem pivotamento ao longo de T1 (J11 = -y passa por zero onde a circunferencia cruza y = 0):")
regs_sp = newton_ponto_a_ponto(T1, pivotar=False)
dif = max(erro_angular(a["theta"], b["theta"]) for a, b in zip(regs_c1["T1 (circulo interno)"], regs_sp))
its_sp = [r["it"] for r in regs_sp]
ymin = min(abs(T1.xd(r["t"])[1]) for r in regs_sp)
print("   it. media = %.2f, it. max = %d, falhas = %d, max dif. para a versao com pivo = %.2e rad, "
      "menor |y| na malha = %.2e m" % (np.mean(its_sp), max(its_sp), sum(not r["conv"] for r in regs_sp),
                                        dif, ymin))
tex["C1_sem_pivo"] = "it. media %.2f, it. max %d, dif %.2e, menor |y| %.2e" % (np.mean(its_sp), max(its_sp), dif, ymin)

# ======================================================================
titulo("C2. Formulacao como EDO: J(theta) theta' = x_d'(t), Euler e RK4 do slide 14")
print("Cada avaliacao do lado direito resolve um sistema 3x3 com a nossa LU com pivotamento.")
print("Erro: max sobre a malha de max_i |theta_i(t) - theta_i,analitica(t)| (erro global na norma do maximo);")
print("erro(1): o mesmo so em t = 1; deriva: max_t ||(x, y)(theta) - (x_d, y_d)||_inf")


def campo(traj, K=0.0):
    def f(t, th):
        v = traj.dxd(t)
        if K:
            v = v + K * (traj.xd(t) - cinematica_direta(th))
        return resolve_lu(jacobiana(th), v)
    return f


def roda_edo(traj, metodo, N, K=0.0, ramo0=+1):
    th0 = ik_analitica(traj.xd(0.0), ramo0)
    integ = euler_traj if metodo == "euler" else rk4_traj
    aviso = ""
    with np.errstate(all="ignore"):
        try:
            ts, ys = integ(campo(traj, K), 0.0, th0, 1.0 / N, N)
        except PivoNulo:
            return dict(aviso="pivo nulo", erro=math.nan, deriva=math.nan)
    if not np.all(np.isfinite(ys)):
        aviso = "valor nao finito"
    der = np.array([norma_inf((cinematica_direta(y) - traj.xd(t))[:2]) for t, y in zip(ts, ys)])
    erros = []
    for t, y in zip(ts, ys):
        ta = ik_analitica(traj.xd(t), ramo0)
        if ta is not None:
            erros.append(erro_angular(y, ta))
    ta = ik_analitica(traj.xd(1.0), ramo0)
    erro1 = erro_angular(ys[-1], ta) if ta is not None else math.nan
    return dict(ts=ts, ys=ys, der=der, deriva=float(np.nanmax(der)), erro=max(erros), erro1=erro1,
                aviso=aviso)


NS = [25, 50, 100, 200, 400, 800, 1600, 3200]
CASOS_C2 = [("T1", T1), ("T2, d = 1e-1", t2_tangente(1e-1)), ("T2, d = 1e-2", t2_tangente(1e-2)),
            ("T2, d = 1e-4", t2_tangente(1e-4))]
res_c2 = {}
t0 = time.perf_counter()
for nome, tr in CASOS_C2:
    for met in ("euler", "rk4"):
        res_c2[(nome, met)] = [roda_edo(tr, met, N) for N in NS]
print("(tempo total: %.1f s)" % (time.perf_counter() - t0))
for nome, _ in CASOS_C2:
    print("\n  %s" % nome)
    print("     N      erro Euler   ordem    deriva Euler     erro RK4    ordem    deriva RK4    erro(1) RK4  ordem")
    for i, N in enumerate(NS):
        eE, eR = res_c2[(nome, "euler")][i]["erro"], res_c2[(nome, "rk4")][i]["erro"]
        e1 = res_c2[(nome, "rk4")][i]["erro1"]
        oE = math.log2(res_c2[(nome, "euler")][i - 1]["erro"] / eE) if i else math.nan
        oR = math.log2(res_c2[(nome, "rk4")][i - 1]["erro"] / eR) if i else math.nan
        o1 = math.log2(res_c2[(nome, "rk4")][i - 1]["erro1"] / e1) if i else math.nan
        print("  %5d    %.3e   %6.2f    %.3e      %.3e   %6.2f    %.3e     %.3e   %5.2f"
              % (N, eE, oE, res_c2[(nome, "euler")][i]["deriva"], eR, oR, res_c2[(nome, "rk4")][i]["deriva"],
                 e1, o1))
linhas = []
for i, N in enumerate(NS):
    cel = ["%d" % N]
    for nome, _ in CASOS_C2:
        for met in ("euler", "rk4"):
            e = res_c2[(nome, met)][i]["erro"]
            cel.append("$%s$" % cien(e))
    linhas.append(" & ".join(cel) + r" \\")
cel = ["ordem"]
print("\n  Ordem por minimos quadrados (log10 erro = a + p log10 h), usando so os erros entre 1e-12 e 1e-1:")
ordens = {}
for nome, _ in CASOS_C2:
    for met in ("euler", "rk4"):
        e = np.array([r["erro"] for r in res_c2[(nome, met)]])
        h = 1.0 / np.array(NS)
        sel = (e > 1e-12) & (e < 1e-1)
        if sel.sum() >= 2:
            a = minimos_quadrados(np.column_stack([np.ones(sel.sum()), np.log10(h[sel])]), np.log10(e[sel]))
            p = a[1]
        else:
            p = math.nan
        ordens[(nome, met)] = p
        print("     %-14s %-6s p = %.3f  (%d pontos)" % (nome, met, p, sel.sum()))
        cel.append(br(p, 2))
linhas.append(r"\midrule")
linhas.append(" & ".join(cel) + r" \\")
tex["C2"] = linhas

print("\n  Realimentacao J theta' = x_d' + K (x_d - p(theta)), Euler:")
linhas = []
for nome, tr, N in (("T1", T1, 100), ("T2, d = 1e-2", t2_tangente(1e-2), 200)):
    for K in (0.0, 5.0, 20.0, 50.0):
        r = roda_edo(tr, "euler", N, K)
        print("     %-13s N = %4d  K = %4.0f  deriva max = %.3e m  erro theta(1) = %.3e rad"
              % (nome, N, K, r["deriva"], r["erro"]))
        linhas.append(r"%s & %d & %d & $%s$ & $%s$ \\" % (nome, N, K, cien(r["deriva"]), cien(r["erro"])))
tex["C2_K"] = linhas

print("\n  T3 (a reta sai do espaco de trabalho em t* = %.4f), N = 200:" % T_EST)
res_t3 = {}
for met in ("euler", "rk4"):
    r = roda_edo(T3, met, 200)
    res_t3[met] = r
    ts, ys, der = r["ts"], r["ys"], r["der"]
    th2 = ys[:, 1]
    trocou = np.argmax(np.sign(np.sin(th2)) != np.sign(np.sin(th2[0])))
    print("     %-5s aviso = '%s'  theta2 troca de sinal em t = %s  deriva em t = 0,8: %.3e m  "
          "deriva final = %.3e m  max|delta theta|/h = %.1e rad/s"
          % (met, r["aviso"], ("%.3f" % ts[trocou]) if trocou else "nunca", der[160], der[-1],
             np.nanmax(np.abs(np.diff(ys, axis=0))) * 200))
    for t in (0.80, 0.815, 0.82, 0.825, 0.83, 0.85, 0.9, 1.0):
        k = int(round(t * 200))
        print("         t = %.3f  theta = (% .4f, % .4f, % .4f)  deriva = %.3e m"
              % (ts[k], ys[k, 0], ys[k, 1], ys[k, 2], der[k]))

# ======================================================================
titulo("C3. Alcance critico: sistema aumentado p(t1, 0, t3) = x_d(t) nas incognitas (t1, t3, t)")


def sistema_aumentado(traj):
    def G(zv):
        return cinematica_direta(np.array([zv[0], 0.0, zv[1]])) - traj.xd(zv[2])

    def JG(zv):
        Jt = jacobiana(np.array([zv[0], 0.0, zv[1]]))
        return np.column_stack([Jt[:, 0], Jt[:, 2], -traj.dxd(zv[2])])
    return G, JG


def chute_aumentado(traj, t0):
    pd = traj.xd(t0)
    w = punho(pd)
    a = math.atan2(w[1], w[0])
    return np.array([a, pd[2] - a, t0])


linhas = []
for nome, tr, tref, t0 in (("T3 (cruza a fronteira)", T3, T_EST, 0.5),
                           ("T2, d = 0 (encosta)", t2_tangente(0.0), 0.5, 0.4),
                           ("T2, d = 1e-4 (nao chega)", t2_tangente(1e-4), math.nan, 0.4)):
    G, JG = sistema_aumentado(tr)
    x, hist, motivo, info = newton_sistema(G, JG, chute_aumentado(tr, t0), EPS_N, KMAX)
    erros_t = [abs(h["x"][2] - tref) for h in hist] if not math.isnan(tref) else []
    print("\n  %s: chute t0 = %.2f" % (nome, t0))
    print("     Newton: %d iteracoes, motivo = %s, ||G||_inf = %.2e, t = %.12f, |t - t_ref| = %s"
          % (info["iteracoes"], motivo, hist[-1]["normaF"], x[2],
             "%.2e" % abs(x[2] - tref) if not math.isnan(tref) else "n.a."))
    for h in hist:
        print("        k = %2d  t = %.12f  ||G|| = %.3e  %s" % (
            h["k"], h["x"][2], h["normaF"],
            ("|t - t_ref| = %.3e" % abs(h["x"][2] - tref)) if not math.isnan(tref) else ""))
    p = C = math.nan
    if erros_t:
        e = np.array([v for v in erros_t if v > 1e-15])
        if len(e) >= 4:
            p, C = estima_ordem(e[1:])
            print("     ordem estimada (estima_ordem, sem o chute): p = %.3f; razoes e_{k+1}/e_k finais: %s"
                  % (p, ", ".join("%.3f" % (e[k + 1] / e[k]) for k in range(max(0, len(e) - 5), len(e) - 1))))
    linhas.append(r"%s & %d & %s & $%s$ & %s & %s \\" % (
        nome, info["iteracoes"], motivo, cien(hist[-1]["normaF"]),
        ("$%s$" % cien(abs(x[2] - tref))) if not math.isnan(tref) else "{}", br(p, 2)))

g = lambda t: math.hypot(*punho(T3.xd(t))) - R_EXT
tb, hb = z.bisseccao(g, 0.0, 1.0, eps=1e-10)
rb = z.resumo(hb)
print("\n  Bisseccao do TC1 em g(t) = ||w(t)|| - 1,8 em [0, 1]: %d iteracoes, t = %.12f, |t - t*| = %.2e, %s"
      % (rb["iteracoes"], tb, abs(tb - T_EST), rb["motivo"]))
print("  Tentativa e erro com a malha do C1 (passo 0,005): t* fica entre %.3f e %.3f"
      % (math.floor(T_EST * 200) / 200, math.ceil(T_EST * 200) / 200))
linhas.append(r"bissecção do TC1 em $g(t)$ & %d & resíduo & {} & $%s$ & 1 \\" % (rb["iteracoes"], cien(abs(tb - T_EST))))
tex["C3"] = linhas

# ======================================================================
titulo("C4. Esforco articular E = integral de ||theta'(t)||_2 dt pela regra de Simpson composta (TC4)")
print("theta'(t) = J(theta(t))^-1 x_d'(t) na solucao analitica do ramo +1 (resolvido com a nossa LU).")


def velocidade(traj, t):
    th = ik_analitica(traj.xd(t), +1)
    return resolve_lu(jacobiana(th), traj.dxd(t))


linhas = []
for nome, tr, b in (("T1", T1, 1.0), ("T2, d = 1e-1", t2_tangente(1e-1), 1.0),
                    ("T2, d = 1e-2", t2_tangente(1e-2), 1.0), ("T2, d = 1e-4", t2_tangente(1e-4), 1.0),
                    ("T2, d = 1e-6", t2_tangente(1e-6), 1.0),
                    ("T3 ate t = 0,80", T3, 0.80), ("T3 ate t = 0,82", T3, 0.82),
                    ("T3 ate t = 0,8249", T3, 0.8249)):
    Es, vmax = [], 0.0
    ns = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    for n in ns:
        ts = np.linspace(0.0, b, n + 1)
        v = np.array([velocidade(tr, t) for t in ts])
        vmax = max(vmax, float(np.max(np.abs(v))))
        Es.append(simpson(np.sqrt(np.sum(v * v, axis=1)), b / n))   # ||theta'(t)||_2 em cada no
    difs = [abs(Es[i + 1] - Es[i]) for i in range(len(Es) - 1)]
    ordem = math.log2(difs[-2] / difs[-1]) if min(difs[-2:]) > 1e-13 else math.nan
    n_ok = next((ns[i + 1] for i, d in enumerate(difs) if d < 1e-6 * abs(Es[-1])), None)
    print("  %-17s E = %.8f rad  max|theta'| = %9.3f rad/s  |E_2048 - E_4096| = %.2e  ordem ~ %.2f  "
          "n p/ dif < 1e-6 E: %s" % (nome, Es[-1], vmax, difs[-1], ordem, n_ok))
    print("        E_n: " + "  ".join("%.6f" % e for e in Es))
    linhas.append(r"%s & %s & %s & $%s$ & %s & %s \\" % (
        nome, br(Es[-1], 5), br(vmax, 2), cien(difs[-1]), br(ordem, 2), n_ok if n_ok else "{}"))
tex["C4"] = linhas

# ======================================================================
titulo("C5. Encoders de 12 bits (q = 2 pi / 4096) e tolerancia eps")
q = 2 * math.pi / 4096
print("q = %.4e rad; erro de arredondamento por junta <= q/2 = %.4e rad" % (q, q / 2))
print("Cota de primeira ordem: ||dp_xy||_inf <= ||J_xy||_inf * q/2")
linhas = []
for nome, tr, b in (("T1", T1, 1.0), ("T2, d = 1e-2", t2_tangente(1e-2), 1.0),
                    ("T2, d = 1e-4", t2_tangente(1e-4), 1.0), ("T3 ate t = 0,82", T3, 0.82)):
    emax = cota = phimax = jinv = 0.0
    for t in np.linspace(0.0, b, 201):
        th = ik_analitica(tr.xd(t), +1)
        thq = q * np.round(th / q)
        dp = cinematica_direta(thq) - cinematica_direta(th)
        Jt = jacobiana(th)
        emax = max(emax, norma_inf(dp[:2]))
        phimax = max(phimax, abs(dp[2]))
        cota = max(cota, norma_inf_matriz(Jt[:2]) * q / 2)
        Jinv = np.column_stack([resolve_lu(Jt, e) for e in np.eye(3)])   # inversa pela nossa LU
        jinv = max(jinv, norma_inf_matriz(Jinv))
    print("  %-15s erro de posicao max = %.3f mm  cota = %.3f mm  erro em phi max = %.2e rad  "
          "max ||J^-1||_inf = %.2e  -> erro angular por eps: <= %.1e rad"
          % (nome, emax * 1e3, cota * 1e3, phimax, jinv, jinv * EPS_N))
    linhas.append(r"%s & %s & %s & $%s$ & $%s$ \\" % (nome, br(emax * 1e3, 3), br(cota * 1e3, 3),
                                                       cien(jinv), cien(jinv * EPS_N)))
tex["C5"] = linhas
print("Com o Newton parado em ||F||_inf < eps, o erro de posicao vindo da tolerancia e no maximo eps = 1e-10 m.")

# ======================================================================
titulo("C6. Pontos de passagem: x_w(s) = 1,2 + 0,5/(1 + 25 s^2), y_w(s) = 0,9 s, phi = 0, s em [-1, 1]")
print("Interpolamos x_w(s) pelos pontos de passagem com as diferencas divididas do TC3.")
fx = lambda s: 1.2 + 0.5 / (1 + 25 * s ** 2)
ss = np.linspace(-1, 1, 2001)
resultados_c6 = {}
linhas = []
for n in (10, 16):
    for tipo in ("igualmente espacados", "Chebyshev"):
        nos = np.linspace(-1, 1, n + 1) if tipo[0] == "i" else nos_chebyshev(n, -1, 1)
        c = np.diag(diferencas_divididas(nos, fx(nos)))
        xw = avalia_newton(c, nos, ss)
        yw = 0.9 * ss
        r = np.hypot(xw, yw)
        fora = (r > R_EXT) | (r < R_INT)
        # Newton ponto a ponto pelo caminho interpolado (201 pontos)
        sp = np.linspace(-1, 1, 201)
        xwp = avalia_newton(c, nos, sp)
        bom = ik_analitica(np.array([xwp[0] + L3, 0.9 * sp[0], 0.0]), +1)
        falhas = 0
        if bom is None:
            bom = np.array([0.4, 1.0, -1.4])
        for xv, s in zip(xwp, sp):
            pd = np.array([xv + L3, 0.9 * s, 0.0])
            x, hist, motivo, info = newton_sistema(lambda th: F(th, pd), jacobiana, bom, EPS_N, KMAX)
            if norma_inf(F(x, pd)) < 1e-9:
                bom = x
            else:
                falhas += 1
        dentro = ~fora
        folga = R_EXT - r[dentro].max()
        print("  n = %2d, %-21s max|erro x_w| = %.4f m  max||w|| = %.4f  fora do espaco: %5.1f%% da curva  "
              "Newton falhou em %d de 201 pontos  menor folga ate a fronteira (parte alcancavel) = %.4f m"
              % (n, tipo, np.max(np.abs(xw - fx(ss))), r.max(), 100 * fora.mean(), falhas, folga))
        resultados_c6[(n, tipo)] = (xw, yw)
        linhas.append(r"%d & %s & %s & %s & %s & %d \\" % (
            n, tipo, br(np.max(np.abs(xw - fx(ss))), 4), br(r.max(), 3), br(100 * fora.mean(), 1), falhas))
tex["C6"] = linhas

# ============================================================== figuras
fi = np.linspace(0, 2 * np.pi, 400)

# Figura 1: trajetórias do punho e espaço de trabalho
fig, ax = plt.subplots(figsize=(6.2, 5.6))
for rr in (R_INT, R_EXT):
    ax.plot(rr * np.cos(fi), rr * np.sin(fi), color="0.4", lw=1)
ax.fill(R_EXT * np.cos(fi), R_EXT * np.sin(fi), color="0.93", zorder=0)
ax.fill(R_INT * np.cos(fi), R_INT * np.sin(fi), color="white", zorder=0)
tt = np.linspace(0, 1, 400)
for tr, cor, rot in ((T1, "#1f4e79", "T1"), (t2_tangente(1e-2), "#c55a11", "T2 ($d = 10^{-2}$)"),
                     (T3, "#548235", "T3")):
    W = np.array([punho(tr.xd(t)) for t in tt])
    ax.plot(W[:, 0], W[:, 1], color=cor, lw=2, label=rot)
wst = punho(T3.xd(T_EST))
ax.plot(wst[0], wst[1], "o", color="#548235", ms=7, mfc="white")
ax.annotate("$t^* = %s$" % br(T_EST, 3).replace(",", "{,}"), wst, xytext=(wst[0] - 0.75, wst[1] + 0.35),
            arrowprops=dict(arrowstyle="->", color="0.3"), fontsize=9)
for t in (0.0, 0.5):
    P = pontos_do_braco(ik_analitica(t2_tangente(1e-2).xd(t), +1))
    ax.plot(P[:3, 0], P[:3, 1], "-o", color="0.25", lw=1.2, ms=3,
            label="elos 1 e 2 em T2 ($t = 0$ e $t = 0{,}5$)" if t == 0 else None)
ax.plot(0, 0, "ks", ms=6)
ax.set_aspect("equal")
ax.set_xlabel("$w_x$ (m)")
ax.set_ylabel("$w_y$ (m)")
ax.set_title("Caminho do punho e anel $0{,}2 \\leq \\|w\\| \\leq 1{,}8$")
ax.legend(loc="lower left", fontsize=8)
ax.xaxis.set_major_formatter(VIRGULA)
ax.yaxis.set_major_formatter(VIRGULA)
salva(fig, "eixoC_trajetorias.png")

# Figura 2: Newton ponto a ponto
fig, eixos = plt.subplots(1, 2, figsize=(11, 4.2))
cores = {"T2, d = 1e-2": "#c55a11", "T2, d = 1e-4": "#7030a0", "T2, d = 0": "#1f4e79",
         "T3 (reta que sai)": "#548235"}
rot = {"T2, d = 1e-2": "T2, $d = 10^{-2}$", "T2, d = 1e-4": "T2, $d = 10^{-4}$", "T2, d = 0": "T2, $d = 0$",
       "T3 (reta que sai)": "T3"}
for nome in cores:
    regs = regs_c1[nome]
    eixos[0].plot([r["t"] for r in regs], [r["it"] for r in regs], ".-", color=cores[nome], lw=0.8,
                  ms=3, label=rot[nome])
    conv = [r for r in regs if r["conv"]]
    eixos[1].plot([r["t"] for r in conv], [float(embrulha(r["theta"][1])) for r in conv], ".",
                  color=cores[nome], ms=3, label=rot[nome])
eixos[0].axvline(T_EST, color="0.5", ls=":", lw=1)
eixos[0].set_xlabel("$t$")
eixos[0].set_ylabel("iterações do Newton")
eixos[0].set_title("Iterações por ponto (kmax = 50)")
eixos[0].legend(fontsize=8)
eixos[1].axhline(0, color="0.5", lw=0.8)
eixos[1].set_xlabel("$t$")
eixos[1].set_ylabel("$\\theta_2$ (rad)")
eixos[1].set_title("$\\theta_2$ nos pontos resolvidos, levado para $(-\\pi, \\pi]$")
eixos[1].legend(fontsize=8)
for ax in eixos:
    ax.xaxis.set_major_formatter(VIRGULA)
    ax.yaxis.set_major_formatter(VIRGULA)
salva(fig, "eixoC_newton.png")

# Figura 3: EDO (ordem e deriva em T3)
fig, eixos = plt.subplots(1, 2, figsize=(11, 4.2))
ax = eixos[0]
estilos = {"T1": "-", "T2, d = 1e-2": "--", "T2, d = 1e-4": ":"}
for nome, ls in estilos.items():
    for met, cor in (("euler", "#c55a11"), ("rk4", "#1f4e79")):
        e = [r["erro"] for r in res_c2[(nome, met)]]
        ax.loglog(NS, e, ls, marker="o", ms=3, color=cor,
                  label="%s, %s" % ("Euler" if met == "euler" else "RK4", nome.replace("d = 1e-2", "$d = 10^{-2}$")
                                     .replace("d = 1e-4", "$d = 10^{-4}$")))
nn = np.array([25, 3200])
ax.loglog(nn, 2.0 * (nn / 25.0) ** -1, color="0.6", lw=0.8)
ax.loglog(nn, 1e-3 * (nn / 25.0) ** -4, color="0.6", lw=0.8)
ax.text(700, 0.09, "inclinação $-1$", fontsize=8, color="0.4")
ax.text(60, 3e-9, "inclinação $-4$", fontsize=8, color="0.4")
ax.set_xlabel("número de passos $N$ ($h = 1/N$)")
ax.set_ylabel("maior erro em $\\theta$ no caminho (rad)")
ax.set_title("Euler e RK4 no problema $J\\dot\\theta = \\dot x_d$")
ax.legend(fontsize=7, ncol=2)
ax = eixos[1]
for met, cor, rr in (("euler", "#c55a11", "Euler"), ("rk4", "#1f4e79", "RK4")):
    r = res_t3[met]
    ax.semilogy(r["ts"], np.maximum(r["der"], 1e-17), color=cor, label="EDO, %s ($N = 200$)" % rr)
regs = regs_c1["T3 (reta que sai)"]
ax.semilogy([r["t"] for r in regs], [max(r["res"], 1e-17) for r in regs], ".", color="#548235", ms=3,
            label="Newton ponto a ponto ($\\|F\\|_\\infty$)")
ax.axvline(T_EST, color="0.5", ls=":", lw=1)
ax.text(T_EST + 0.015, 1e-12, "$t^*$", ha="left", fontsize=10)
ax.set_xlabel("$t$")
ax.set_ylabel("erro de posição (m)")
ax.set_title("T3: o que cada abordagem mostra depois de $t^*$")
ax.legend(fontsize=8, loc="upper left")
ax.xaxis.set_major_formatter(VIRGULA)
salva(fig, "eixoC_edo.png")

# Figura 4: Runge
fig, eixos = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, n in zip(eixos, (10, 16)):
    ax.plot(R_EXT * np.cos(fi), R_EXT * np.sin(fi), color="0.4", lw=1)
    ax.fill(R_EXT * np.cos(fi), R_EXT * np.sin(fi), color="0.93", zorder=0)
    ax.plot(fx(ss), 0.9 * ss, color="k", lw=2, label="caminho desejado")
    for tipo, cor in (("igualmente espacados", "#c55a11"), ("Chebyshev", "#1f4e79")):
        xw, yw = resultados_c6[(n, tipo)]
        ax.plot(xw, yw, color=cor, lw=1.3, label="nós %s" % ("igualmente espaçados" if tipo[0] == "i" else
                                                             "de Chebyshev"))
        nos = np.linspace(-1, 1, n + 1) if tipo[0] == "i" else nos_chebyshev(n, -1, 1)
        ax.plot(fx(nos), 0.9 * nos, "o", color=cor, ms=3.5)
    ax.set_xlim(0.0, 2.6)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.set_xlabel("$w_x$ (m)")
    ax.set_ylabel("$w_y$ (m)")
    ax.set_title("%d pontos de passagem (grau %d)" % (n + 1, n))
    ax.legend(fontsize=7, loc="lower left")
    ax.xaxis.set_major_formatter(VIRGULA)
    ax.yaxis.set_major_formatter(VIRGULA)
salva(fig, "eixoC_runge.png")

# ======================================================================
titulo("Linhas para as tabelas do relatorio")
for k, v in tex.items():
    print("==", k)
    if isinstance(v, list):
        for l in v:
            print(l)
    else:
        print(v)
