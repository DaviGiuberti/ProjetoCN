"""Eixo A: método de Newton e fatoração LU.

A1  convergência no interior (quadrática) e na fronteira (theta2* = 0)
A2  pivotamento: LU com e sem pivotamento quando J11 = -y é pequeno
A3  Newton discretizado: erro da Jacobiana em função de h e efeito no Newton
A4  Jacobiana congelada: Newton com uma fatoração só, numa pose e numa
    trajetória

Rode com:  python codigo/eixo_a.py   (grava saida_eixo_a.txt)
"""
import math

import numpy as np
import matplotlib.pyplot as plt

from metodos import (newton_sistema, norma_inf, norma_inf_matriz, estima_ordem, lu_fatora,
                     lu_resolve, resolve_lu, qr_resolve, resolve_exato,
                     fator_crescimento, jacobiana_discreta, EPS, PivoNulo)
from robo import (F, jacobiana, cinematica_direta, ik_analitica, punho,
                  erro_angular, kappa2, L_NOM)
from util import grava_saida, titulo, salva, br, cien, VIRGULA

grava_saida("saida_eixo_a.txt")
EPS_N, KMAX = 1e-10, 50


def chute_geometrico(pd, ramo=+1):
    w = punho(pd)
    a = math.atan2(w[1], w[0])
    return np.array([a, ramo * math.pi / 2, pd[2] - a - ramo * math.pi / 2])


def erros_hist(hist, ref):
    return np.array([erro_angular(h["x"], ref) for h in hist])


def ordem_assintotica(e, piso=1e-14, teto=0.5, ultimos=None):
    """Escolhe os pares (e_k, e_(k+1)) da fase final: e_k abaixo de 'teto',
    e_(k+1) acima do piso de arredondamento e erro caindo. Devolve p, C e
    os índices k usados."""
    ks = [k for k in range(len(e) - 1)
          if e[k] < teto and e[k + 1] > piso and e[k + 1] < e[k]]
    if ultimos is not None:
        ks = ks[-ultimos:]
    if len(ks) < 2:
        return math.nan, math.nan, ks
    sel = [e[k] for k in ks] + [e[ks[-1] + 1]]
    # pares consecutivos dentro da seleção
    p, C = estima_ordem(np.array(sel))
    return p, C, ks


# ======================================================================
titulo("A1a. Convergencia no interior: pose 1, ramo +1, chute geometrico")
pd1 = np.array([1.2, 0.8, math.pi / 4])
ref1 = ik_analitica(pd1, +1)
x, hist, motivo, info = newton_sistema(lambda t: F(t, pd1), jacobiana,
                                       chute_geometrico(pd1), EPS_N, KMAX)
e1 = erros_hist(hist, ref1)
print("theta* = %s   kappa2(J(theta*)) = %.3f" % (np.round(ref1, 6), kappa2(jacobiana(ref1))))
print(" k   e_k = ||theta_k - theta*||_inf   expoente   ||F||_inf     ||s||_inf    e_k/e_(k-1)^2")
linhas_a1 = []
for k, h in enumerate(hist):
    expo = math.floor(math.log10(e1[k])) if e1[k] > 0 else None
    raz = e1[k] / e1[k - 1] ** 2 if k > 0 and e1[k] > 0 else math.nan
    print("%2d   %.6e                  %4s     %.3e    %.3e    %.3f"
          % (k, e1[k], expo, h["normaF"], h["normaS"], raz))
    linhas_a1.append(r"%d & $%s$ & $%s$ & $%s$ & %s \\" % (
        k, cien(e1[k], 3), cien(h["normaF"], 3),
        cien(h["normaS"], 3) if not math.isnan(h["normaS"]) else "{}",
        br(raz, 3) if not math.isnan(raz) else "{}"))
p_int, C_int, ks_int = ordem_assintotica(e1)
print("motivo = %s, %d iteracoes" % (motivo, info["iteracoes"]))
print("Ordem por minimos quadrados (pares k = %s): p = %.3f, C = %.3f" % (ks_int, p_int, C_int))

# ----------------------------------------------------------------------
titulo("A1b. Fronteira: theta* = (0,4; 0; -0,3), braco esticado")
ref_f = np.array([0.4, 0.0, -0.3])
pdf = cinematica_direta(ref_f)
print("p_d = %s, ||w|| = %.16f (L1 + L2 = 1,8)" % (pdf, float(np.hypot(*punho(pdf)))))
x0f = chute_geometrico(pdf)
print("chute geometrico: %s" % x0f)
# (i) com o critério de parada normal
x, histf, motivo_f, infof = newton_sistema(lambda t: F(t, pdf), jacobiana, x0f, EPS_N, KMAX)
ef = erros_hist(histf, ref_f)
print("(i) eps = 1e-10: motivo = %s, %d iteracoes, erro final = %.3e, ||F|| final = %.3e"
      % (motivo_f, infof["iteracoes"], ef[-1], histf[-1]["normaF"]))
print("    theta final = %s" % histf[-1]["x"])
# (ii) sem tolerância, até kmax, para ver onde o erro para de cair
x, histf2, motivo_f2, infof2 = newton_sistema(lambda t: F(t, pdf), jacobiana, x0f, 0.0, 60)
ef2 = erros_hist(histf2, ref_f)
print("(ii) eps = 0, kmax = 60: motivo = %s" % motivo_f2)
print(" k   e_k          e_k/e_(k-1)   theta2_k        ||F||_inf     ||s||_inf")
linhas_a1b = []
for k, h in enumerate(histf2):
    raz = ef2[k] / ef2[k - 1] if k > 0 and ef2[k - 1] > 0 else math.nan
    print("%2d   %.4e   %.6f      % .4e   %.3e    %.3e"
          % (k, ef2[k], raz, h["x"][1], h["normaF"], h["normaS"]))
    if k <= 40 and (k % 4 == 0 or k <= 2):
        linhas_a1b.append(r"%d & $%s$ & %s & $%s$ & $%s$ \\" % (
            k, cien(ef2[k], 3), br(raz, 4) if not math.isnan(raz) else "{}",
            cien(h["normaF"], 3), cien(h["normaS"], 3) if not math.isnan(h["normaS"]) else "{}"))
p_f, C_f, ks_f = ordem_assintotica(ef2, piso=1e-7, teto=0.1)
print("Ordem por minimos quadrados na fronteira (pares k = %s ... %s): p = %.4f, C = %.4f"
      % (ks_f[:1], ks_f[-1:], p_f, C_f))
emin = float(np.min(ef2))
print("Menor erro alcancado: %.3e (k = %d); raiz(eps_maq) = %.3e"
      % (emin, int(np.argmin(ef2)), math.sqrt(EPS)))

# ----------------------------------------------------------------------
titulo("A1c. Alvos cada vez mais perto da fronteira: theta* = (0,4; d; -0,3 - d)")
print("  d = theta2*      kappa2(J*)      it   motivo    erro final    p (ultimos pares)")
linhas_a1c = []
curvas = {}
for d in (1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 0.0):
    ref = np.array([0.4, d, -0.3 - d])
    pd = cinematica_direta(ref)
    x, h_, mot, inf_ = newton_sistema(lambda t: F(t, pd), jacobiana, chute_geometrico(pd), EPS_N, KMAX)
    e = erros_hist(h_, ref)
    p_, C_, ks_ = ordem_assintotica(e, piso=1e-13, teto=0.5, ultimos=3)
    k2 = kappa2(jacobiana(ref))
    print("  %-10g    %-12.4e   %2d   %-8s  %.3e     %.3f"
          % (d, k2, inf_["iteracoes"], mot, e[-1], p_))
    linhas_a1c.append(r"$%s$ & $%s$ & %d & $%s$ & %s \\" % (
        cien(d, 0) if d not in (0.0, 1.0) else ("0" if d == 0 else "1"),
        cien(k2, 2) if math.isfinite(k2) else r"\infty", inf_["iteracoes"], cien(e[-1], 1),
        br(p_, 2) if not math.isnan(p_) else "{}"))
    curvas[d] = e

# figura A1
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.semilogy(range(len(e1)), e1, "o-", color="#1f4e79", label="interior (pose 1, $\\theta_2^* = 2{,}04$)")
for d, cor in ((1e-2, "#548235"), (1e-4, "#7f6000")):
    ax.semilogy(range(len(curvas[d])), curvas[d], "s-", ms=4, color=cor,
                label="$\\theta_2^* = 10^{%d}$" % round(math.log10(d)))
ax.semilogy(range(len(ef2)), ef2, "^-", ms=3, color="#c00000",
            label="fronteira, $\\theta_2^* = 0$ (sem parar)")
ax.axhline(math.sqrt(EPS), color="0.5", ls=":", lw=1)
ax.text(45, math.sqrt(EPS) * 1.6, "$\\sqrt{\\epsilon_{máq}}$", color="0.4")
ax.set_xlabel("iteração $k$")
ax.set_ylabel("$\\|\\theta^{(k)} - \\theta^*\\|_\\infty$ (rad)")
ax.set_ylim(1e-17, 10)
ax.legend(fontsize=8)
salva(fig, "eixoA_convergencia.png")

# ======================================================================
titulo("A2a. Pivotamento: J11 = -y pequeno longe da singularidade")
# theta2 = 1,2 rad e theta3 = -0,5 rad fixos; theta1 escolhido para y = delta
t2, t3 = 1.2, -0.5
z = L_NOM[0] + L_NOM[1] * np.exp(1j * t2) + L_NOM[2] * np.exp(1j * (t2 + t3))
alfa, R = np.angle(z), abs(z)
s_true = np.array([1.0, -2.0, 0.5])
print("theta2 = %.2f, theta3 = %.2f; y(theta1) = |z| sen(theta1 + alfa), |z| = %.4f" % (t2, t3, R))
print("Sistema J s = b com b = J s_verdadeiro, s_verdadeiro = %s" % s_true)
print("erro = ||s - s_exato||_inf / ||s_exato||_inf, s_exato em fracoes exatas")
print("  delta      J11 = -y        kappa2(J)   cresc. sem piv.   erro sem piv.   erro com piv.   erro QR")
linhas_a2 = []
dados_piv = []
for j in range(1, 17):
    delta = 10.0 ** (-j)
    t1 = -alfa + math.asin(delta / R)
    th = np.array([t1, t2, t3])
    J = jacobiana(th)
    b = J @ s_true
    s_ex = resolve_exato(J, b)
    erro = lambda s: norma_inf(s - s_ex) / norma_inf(s_ex)
    e_sem = erro(resolve_lu(J, b, pivotar=False))
    e_com = erro(resolve_lu(J, b, pivotar=True))
    e_qr = erro(qr_resolve(J, b))
    g = fator_crescimento(J)
    k2 = kappa2(J)
    dados_piv.append((delta, -J[0, 0], e_sem, e_com, e_qr, g))
    print("  1e-%02d   % .3e     %.3f       %.3e         %.3e       %.3e       %.3e"
          % (j, J[0, 0], k2, g, e_sem, e_com, e_qr))
    if j in (1, 2, 4, 6, 8, 10, 12, 14, 16):
        linhas_a2.append(r"$10^{-%d}$ & $%s$ & $%s$ & $%s$ & $%s$ & $%s$ \\" % (
            j, cien(J[0, 0], 2), cien(g, 1), cien(e_sem, 1), cien(e_com, 1), cien(e_qr, 1)))
print("kappa2(J) neste trecho fica em %.3f (nao depende de theta1)" % k2)

titulo("A2b. Perto da singularidade, longe do eixo x (y ~ 1): o problema, nao o algoritmo")
print("  theta2      kappa2(J)      kappa2*eps     erro sem piv.   erro com piv.   erro QR")
linhas_a2b = []
for j in (1, 2, 4, 6, 8, 10, 12, 14):
    t2s = 10.0 ** (-j)
    th = np.array([0.6, t2s, -0.4])
    J = jacobiana(th)
    b = J @ s_true
    s_ex = resolve_exato(J, b)
    erro = lambda s: norma_inf(s - s_ex) / norma_inf(s_ex)
    k2 = kappa2(J)
    e_sem = erro(resolve_lu(J, b, pivotar=False))
    e_com = erro(resolve_lu(J, b, pivotar=True))
    e_qr = erro(qr_resolve(J, b))
    print("  1e-%02d    %.3e      %.3e      %.3e       %.3e       %.3e"
          % (j, k2, k2 * EPS, e_sem, e_com, e_qr))
    linhas_a2b.append(r"$10^{-%d}$ & $%s$ & $%s$ & $%s$ & $%s$ & $%s$ \\" % (
        j, cien(k2, 1), cien(k2 * EPS, 1), cien(e_sem, 1), cien(e_com, 1), cien(e_qr, 1)))
print("y nesse caso = %.3f (J11 = %.3f)" % (cinematica_direta(th)[1], jacobiana(th)[0, 0]))

titulo("A2c. Newton com e sem pivotamento em poses sobre o eixo x")
print("  pose                 ramo   com piv.: it, motivo, erro     sem piv.: it, motivo, erro")
linhas_a2c = []
for pd in ([1.5, 0.0, 0.0], [1.2, 0.0, 0.5], [0.9, 0.0, -1.0], [2.0, 0.0, 0.0]):
    pd = np.array(pd)
    for ramo in (+1, -1):
        ref = ik_analitica(pd, ramo)
        res = []
        for piv in (True, False):
            x, h_, mot, inf_ = newton_sistema(lambda t: F(t, pd), jacobiana,
                                              chute_geometrico(pd, ramo), EPS_N, KMAX, pivotar=piv)
            menor_piv = min(abs(hh["x"][0] * 0 + cinematica_direta(hh["x"])[1]) for hh in h_)
            res.append((inf_["iteracoes"], mot, erro_angular(x, ref), menor_piv))
        print("  (%.1f, %.1f, %.1f)   %+d     %2d %-8s %.1e          %2d %-8s %.1e   min|y_k| = %.1e"
              % (pd[0], pd[1], pd[2], ramo, res[0][0], res[0][1], res[0][2],
                 res[1][0], res[1][1], res[1][2], res[1][3]))
        linhas_a2c.append(r"$(%s;\ %s;\ %s)$ & $%+d$ & %d & $%s$ & %d & $%s$ & $%s$ \\" % (
            br(pd[0], 1), br(pd[1], 1), br(pd[2], 1), ramo, res[0][0], cien(res[0][2], 1),
            res[1][0], cien(res[1][2], 1), cien(res[1][3], 1)))

titulo("A2d. Newton com chute em cima do eixo x (y0 = delta) e alvo longe: pose 2, ramo +1")
pd2 = np.array([0.5, 1.4, math.pi / 2])
ref2 = ik_analitica(pd2, +1)
print("chute: theta0 = (theta1 com y = delta, 1,2, -0,5); passo inicial grande com pivo pequeno")
print("  delta      com piv.: it, motivo, erro      sem piv.: it, motivo, erro     ||s0 sem - s0 com||/||s0 com||")
linhas_a2d = []
for j in (2, 4, 8, 12, 14, 15, 16):
    delta = 10.0 ** (-j)
    th0 = np.array([-alfa + math.asin(delta / R), t2, t3])
    res = []
    for piv in (True, False):
        x, h_, mot, inf_ = newton_sistema(lambda t: F(t, pd2), jacobiana, th0, EPS_N, KMAX, pivotar=piv)
        res.append((inf_["iteracoes"], mot, erro_angular(x, ref2) if mot != "kmax" else math.nan))
    J0 = jacobiana(th0)
    s_com = resolve_lu(J0, -F(th0, pd2), True)
    s_sem = resolve_lu(J0, -F(th0, pd2), False)
    d_passo = norma_inf(s_sem - s_com) / norma_inf(s_com)
    print("  1e-%02d    %2d %-8s %.1e           %2d %-8s %.1e          %.2e"
          % (j, res[0][0], res[0][1], res[0][2], res[1][0], res[1][1], res[1][2], d_passo))
    outra = "" if res[1][2] < 1e-6 else r"$^\dagger$"
    linhas_a2d.append(r"$10^{-%d}$ & %d & $%s$ & %d%s & $%s$ & $%s$ \\" % (
        j, res[0][0], cien(res[0][2], 1), res[1][0], outra, cien(res[1][2], 1), cien(d_passo, 1)))

# figura A2
dp = np.array(dados_piv)
fig, ax = plt.subplots(figsize=(6.6, 4.0))
ax.loglog(dp[:, 0], dp[:, 2], "o-", color="#c00000", label="LU sem pivotamento")
ax.loglog(dp[:, 0], np.maximum(dp[:, 3], 1e-17), "s-", color="#1f4e79", label="LU com pivotamento")
ax.loglog(dp[:, 0], np.maximum(dp[:, 4], 1e-17), "^--", color="#548235", label="QR (Householder)")
ax.loglog(dp[:, 0], EPS / dp[:, 0], ":", color="0.4", label="$\\epsilon_{máq}/|J_{11}|$")
ax.invert_xaxis()
ax.set_xlabel("$|J_{11}| = |y|$ (m)")
ax.set_ylabel("erro relativo em $s$ (norma $\\infty$)")
ax.set_ylim(1e-17, 1)
ax.legend(fontsize=8)
salva(fig, "eixoA_pivotamento.png")

# ======================================================================
titulo("A3a. Jacobiana discreta: erro em funcao de h (pose 1, theta = theta*)")
Jex = jacobiana(ref1)
hs = 10.0 ** np.arange(-16, 0.5, 0.5)
erros_h = []
for h in hs:
    Jh = jacobiana_discreta(lambda t: F(t, pd1), ref1, h)
    erros_h.append(norma_inf_matriz(Jh - Jex) / norma_inf_matriz(Jex))
erros_h = np.array(erros_h)
i_min = int(np.argmin(erros_h))
print("  h          ||J_h - J||_inf / ||J||_inf")
for h, e in zip(hs, erros_h):
    print("  %.1e    %.3e" % (h, e))
print("Menor erro: %.3e em h = %.1e (raiz(eps) = %.1e)" % (erros_h[i_min], hs[i_min], math.sqrt(EPS)))

titulo("A3b. Newton discretizado: iteracoes ate ||F|| < 1e-10 ou ||s|| < 1e-10 (kmax = 50)")
H_LISTA = (1e-15, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 0.3, 1.0)
ALVOS = [("pose 1 (theta2* = 2,04)", pd1, ref1)]
for d in (1e-1, 1e-2, 1e-3):
    ref = np.array([0.4, d, -0.3 - d])
    ALVOS.append(("theta2* = %g" % d, cinematica_direta(ref), ref))
cab = "  alvo                    analitica | " + " | ".join("h=%.0e" % h for h in H_LISTA)
print(cab)
linhas_a3 = []
for nome, pd, ref in ALVOS:
    x, h_, mot, inf_ = newton_sistema(lambda t: F(t, pd), jacobiana, chute_geometrico(pd), EPS_N, KMAX)
    linha = "  %-22s  %2d (%.0e) | " % (nome, inf_["iteracoes"], erro_angular(x, ref))
    celulas = ["%d" % inf_["iteracoes"]]
    for h in H_LISTA:
        x, h_, mot, inf_ = newton_sistema(lambda t: F(t, pd), jacobiana, chute_geometrico(pd),
                                          EPS_N, KMAX, h=h)
        e = erro_angular(x, ref)
        marca = "*" if mot == "kmax" else ""
        linha += "%2d%s(%.0e) | " % (inf_["iteracoes"], marca, e)
        marca_tex = "*" if mot == "kmax" else (r"$^\dagger$" if e > 1e-6 else "")
        celulas.append("%d%s" % (inf_["iteracoes"], marca_tex))
    print(linha)
    linhas_a3.append(r"%s & %s \\" % (nome, " & ".join(celulas)))
print("(* = parou em kmax sem convergir; entre parenteses o erro final em theta;")
print(" na tabela do LaTeX, dagger = convergiu para outra solucao, erro > 1e-6)")
print("sigma_min(J(theta*)) para cada alvo:", ["%.2e" % np.linalg.svd(jacobiana(r), compute_uv=False)[-1] for _, _, r in ALVOS])

# figura A3
fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.loglog(hs, erros_h, "o-", color="#1f4e79", ms=4, label="medido")
M2 = float(np.sum(L_NOM))
ax.loglog(hs, hs / 2 * M2 / norma_inf_matriz(Jex), "--", color="#c55a11", label="truncamento $\\sim h$")
ax.loglog(hs, 2 * EPS * 2.0 / hs / norma_inf_matriz(Jex), ":", color="#548235", label="cancelamento $\\sim \\epsilon_{máq}/h$")
ax.axvline(math.sqrt(EPS), color="0.5", lw=1)
ax.set_xlabel("$h$")
ax.set_ylabel("$\\|J_h - J\\|_\\infty / \\|J\\|_\\infty$")
ax.set_ylim(1e-11, 10)
ax.legend(fontsize=8)
salva(fig, "eixoA_jacobiana_discreta.png")

# ======================================================================
titulo("A4a. Jacobiana congelada numa pose (pose 1)")
for nome, x0 in (("chute geometrico", chute_geometrico(pd1)),
                 ("chute a 0,05 rad de theta*", ref1 + 0.05)):
    for cong in (False, True):
        x, h_, mot, inf_ = newton_sistema(lambda t: F(t, pd1), jacobiana, x0, EPS_N, KMAX, congelar=cong)
        print("  %-28s congelada=%-5s it=%2d fatoracoes=%2d motivo=%-8s erro=%.1e"
              % (nome, cong, inf_["iteracoes"], inf_["fatoracoes"], mot, erro_angular(x, ref1)))

titulo("A4b. Jacobiana congelada numa trajetoria (circunferencia T1, N = 200 pontos)")
# mesma trajetória T1 do Eixo C: centro (1,3; 0,3), raio 0,4, phi = 0
N = 200
ts = np.linspace(0.0, 1.0, N + 1)
alvos = [np.array([1.3 + 0.4 * math.cos(2 * math.pi * t), 0.3 + 0.4 * math.sin(2 * math.pi * t), 0.0])
         for t in ts]
theta_ini = ik_analitica(alvos[0], +1)


def rastreia(estrategia):
    theta = theta_ini.copy()
    fator = None
    tot_it = tot_fat = falhas = 0
    pior = 0.0
    for pd in alvos[1:]:
        if estrategia == "completo":
            x, h_, mot, inf_ = newton_sistema(lambda t: F(t, pd), jacobiana, theta, EPS_N, KMAX)
        elif estrategia == "congelada no ponto":
            x, h_, mot, inf_ = newton_sistema(lambda t: F(t, pd), jacobiana, theta, EPS_N, KMAX, congelar=True)
        else:   # reaproveita a fatoração do ponto anterior; refatora só se falhar
            x, h_, mot, inf_ = newton_sistema(lambda t: F(t, pd), jacobiana, theta, EPS_N, 10,
                                              congelar=True, fator=fator)
            if mot == "kmax":
                tot_it += inf_["iteracoes"]
                x, h_, mot, inf_ = newton_sistema(lambda t: F(t, pd), jacobiana, theta, EPS_N, KMAX,
                                                  congelar=True)
            fator = inf_["fator"]
        tot_it += inf_["iteracoes"]
        tot_fat += inf_["fatoracoes"]
        falhas += mot == "kmax"
        pior = max(pior, erro_angular(x, ik_analitica(pd, +1)))
        theta = x
    return tot_it, tot_fat, falhas, pior


n = 3
print("  custo por fatoracao ~ 2n^3/3 = %d; por par de substituicoes ~ 2n^2 = %d (n = 3)"
      % (round(2 * n ** 3 / 3), 2 * n ** 2))
print("  estrategia                    iteracoes  fatoracoes  falhas  pior erro    operacoes (fat*18 + it*18)")
linhas_a4 = []
for est in ("completo", "congelada no ponto", "reaproveita do ponto anterior"):
    it_, fat_, fal_, pior_ = rastreia(est)
    ops = fat_ * round(2 * n ** 3 / 3) + it_ * 2 * n ** 2
    print("  %-29s %5d      %5d       %2d     %.1e      %d" % (est, it_, fat_, fal_, pior_, ops))
    linhas_a4.append(r"%s & %d & %d & %d & $%s$ & %d \\" % (est, it_, fat_, fal_, cien(pior_, 1), ops))

titulo("Linhas para as tabelas do relatorio")
for nome, ls in (("A1a", linhas_a1), ("A1b", linhas_a1b), ("A1c", linhas_a1c), ("A2a", linhas_a2),
                 ("A2b", linhas_a2b), ("A2c", linhas_a2c), ("A2d", linhas_a2d), ("A3b", linhas_a3),
                 ("A4b", linhas_a4)):
    print("== %s" % nome)
    for l in ls:
        print(l)
