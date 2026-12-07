"""Eixo B: condicionamento, escala e tratamento da singularidade.

B1  kappa2(J) em função da distância à singularidade
B2  unidades: metros, milímetros, quilômetros e o reescalonamento D
B3  LU x QR: erro em função de kappa2
B4  passo amortecido: lambda como zero de função (bissecção, Newton, secante)
B5  Jacobiana transposta: taxa observada x (kappa^2 - 1)/(kappa^2 + 1)
B6  taxa de sucesso: Newton, passo amortecido e Jacobiana transposta (Monte Carlo)
B7  alvos perto da fronteira, na fronteira e fora do espaço de trabalho

Rode com:  python codigo/eixo_b.py   (grava saida_eixo_b.txt)
"""
import math
import time

import numpy as np
import matplotlib.pyplot as plt

from metodos import (newton_sistema, newton_amortecido, jacobiana_transposta,
                     lambda_do_raio, passo_amortecido, resolve_lu, qr_resolve,
                     resolve_exato, norma_inf, norma_2, estima_ordem,
                     minimos_quadrados, EPS)
from robo import (F, jacobiana, cinematica_direta, ik_analitica, punho,
                  erro_angular, kappa2, sigmas, L_NOM, ELL)
from util import grava_saida, titulo, salva, br, cien, VIRGULA

grava_saida("saida_eixo_b.txt")
EPS_N, KMAX = 1e-10, 50
D = np.diag([1 / ELL, 1 / ELL, 1.0])          # reescalonamento da proposta


def chute_geometrico(pd, ramo=+1):
    w = punho(pd)
    a = math.atan2(w[1], w[0])
    return np.array([a, ramo * math.pi / 2, pd[2] - a - ramo * math.pi / 2])


tex = {}

# ======================================================================
titulo("B1. kappa2(J) em funcao da distancia a singularidade (theta1 = 0,4; theta3 = -0,3)")
d = np.logspace(-8, 0, 41)
k_zero = np.array([kappa2(jacobiana([0.4, x, -0.3])) for x in d])
k_pi = np.array([kappa2(jacobiana([0.4, math.pi - x, -0.3])) for x in d])
kD_zero = np.array([kappa2(D @ jacobiana([0.4, x, -0.3])) for x in d])
sel = d <= 1e-2
a0 = minimos_quadrados(np.column_stack([np.ones(sel.sum()), np.log10(d[sel])]), np.log10(k_zero[sel]))
a1 = minimos_quadrados(np.column_stack([np.ones(sel.sum()), np.log10(d[sel])]), np.log10(k_pi[sel]))
print("Reta log10 kappa2 = a + b log10(dist), dist <= 1e-2:")
print("  perto de theta2 = 0 : b = %.4f, 10^a = %.3f" % (a0[1], 10 ** a0[0]))
print("  perto de theta2 = pi: b = %.4f, 10^a = %.3f" % (a1[1], 10 ** a1[0]))
print("  kappa2 * |sen theta2| em dist = 1e-8: %.3f (theta2 -> 0) e %.3f (theta2 -> pi)"
      % (k_zero[0] * math.sin(d[0]), k_pi[0] * math.sin(d[0])))
print("  dist       kappa2(J) t2=dist   kappa2*dist   kappa2(J) t2=pi-dist   kappa2(DJ) t2=dist")
linhas = []
for x, kz, kp, kd in zip(d, k_zero, k_pi, kD_zero):
    if abs(math.log10(x) - round(math.log10(x))) < 1e-9:
        print("  %.0e    %.4e         %.4f        %.4e            %.4e" % (x, kz, kz * x, kp, kd))
        linhas.append(r"$10^{%d}$ & $%s$ & %s & $%s$ & $%s$ \\" % (
            round(math.log10(x)), cien(kz, 3), br(kz * x, 3), cien(kp, 3), cien(kd, 3)))
tex["B1"] = linhas

print("\nDependencia de theta1 e theta3 (theta2 = 1,0):")
for t1 in (0.0, 1.0, 2.5):
    print("  theta1 = %.1f, theta3 = -0,3:  kappa2 = %.6f" % (t1, kappa2(jacobiana([t1, 1.0, -0.3]))))
linhas = []
for t3 in (-math.pi / 2, 0.0, math.pi / 2, math.pi):
    k = kappa2(jacobiana([0.4, 1.0, t3]))
    print("  theta1 = 0,4, theta3 = %+.4f: kappa2 = %.4f" % (t3, k))
    linhas.append("%s & %s \\\\" % (br(t3, 4), br(k, 3)))
tex["B1b"] = linhas

fig, ax = plt.subplots(figsize=(6.6, 4.0))
ax.loglog(d, k_zero, "o-", ms=3, color="#1f4e79", label="$\\theta_2 \\to 0$ (esticado)")
ax.loglog(d, k_pi, "s--", ms=3, color="#c55a11", label="$\\theta_2 \\to \\pi$ (dobrado)")
ax.loglog(d, kD_zero, "^:", ms=3, color="#548235", label="$\\kappa_2(DJ)$, $\\theta_2 \\to 0$")
ax.loglog(d, 10 ** a0[0] * d ** -1.0, color="0.5", lw=0.8, label="inclinação $-1$")
ax.set_xlabel("distância à singularidade, $|\\theta_2|$ ou $|\\theta_2 - \\pi|$ (rad)")
ax.set_ylabel("$\\kappa_2$")
ax.legend(fontsize=8)
salva(fig, "eixoB_kappa.png")

# ======================================================================
titulo("B2. Unidades: kappa2 em m, mm e km e com D = diag(1/l, 1/l, 1)")
U = {"m": 1.0, "mm": 1e3, "km": 1e-3}
linhas = []
print("  theta2     kappa2 (m)     kappa2 (mm)     kappa2 (km)    kappa2(DJ) m   kappa2(DJ) mm   kappa2(DJ) km")
for t2 in (1.2, 1e-2, 1e-4):
    th = np.array([0.4, t2, -0.3])
    J = jacobiana(th)
    ks = {u: kappa2(np.diag([c, c, 1.0]) @ J) for u, c in U.items()}
    kds = {u: kappa2(np.diag([1 / (ELL * c), 1 / (ELL * c), 1.0]) @ np.diag([c, c, 1.0]) @ J)
           for u, c in U.items()}
    print("  %-8g   %.4e     %.4e      %.4e     %.4e     %.4e      %.4e"
          % (t2, ks["m"], ks["mm"], ks["km"], kds["m"], kds["mm"], kds["km"]))
    linhas.append(r"$%s$ & $%s$ & $%s$ & $%s$ & $%s$ \\" % (
        br(t2, 1) if t2 > 0.1 else cien(t2, 0), cien(ks["m"], 2), cien(ks["mm"], 2),
        cien(ks["km"], 2), cien(kds["m"], 2)))
tex["B2"] = linhas

print("\nNewton na pose 1 com F em m, mm e km (eps = 1e-10 em todas):")
pd1 = np.array([1.2, 0.8, math.pi / 4])
ref1 = ik_analitica(pd1, +1)
linhas = []
for nome_alvo, pd, ref in (("pose 1", pd1, ref1),
                           ("theta2* = 1e-3", cinematica_direta([0.4, 1e-3, -0.301]),
                            np.array([0.4, 1e-3, -0.301]))):
    iterados = {}
    for u, c in U.items():
        S = np.diag([c, c, 1.0])
        x, h, mot, inf = newton_sistema(lambda t: S @ F(t, pd), lambda t: S @ jacobiana(t),
                                        chute_geometrico(pd), EPS_N, KMAX)
        iterados[u] = np.array([hh["x"] for hh in h])
        erro_pos = norma_inf(cinematica_direta(x)[:2] - pd[:2])
        print("  %-15s %-3s it = %2d  motivo = %-8s  erro em theta = %.2e rad  erro de posicao = %.2e m"
              % (nome_alvo, u, inf["iteracoes"], mot, erro_angular(x, ref), erro_pos))
        linhas.append(r"%s & %s & %d & $%s$ & $%s$ \\" % (
            nome_alvo if u == "m" else "", u, inf["iteracoes"], cien(erro_angular(x, ref), 1),
            cien(erro_pos, 1)))
    n = min(len(v) for v in iterados.values())
    dif = max(np.max(np.abs(iterados["mm"][:n] - iterados["m"][:n])),
              np.max(np.abs(iterados["km"][:n] - iterados["m"][:n])))
    print("  maior diferenca entre os iterados theta^(k) nas tres unidades (k comuns): %.2e" % dif)
tex["B2b"] = linhas

# ======================================================================
titulo("B3. LU x QR: erro relativo em funcao de kappa2 (20 lados direitos por ponto)")
rng = np.random.default_rng(2026)
t2s = np.logspace(-1, -15, 29)
res_b3 = []
print("  theta2     kappa2       kappa*eps      LU med.     LU max      QR med.     QR max      numpy max")
linhas = []
for t2 in t2s:
    th = np.array([0.6, t2, -0.4])
    J = jacobiana(th)
    k2 = kappa2(J)
    eLU, eQR, eNP = [], [], []
    for _ in range(20):
        s_true = rng.normal(size=3)
        b = J @ s_true
        s_ex = resolve_exato(J, b)
        e = lambda s: norma_2(s - s_ex) / norma_2(s_ex)
        eLU.append(e(resolve_lu(J, b, True)))
        eQR.append(e(qr_resolve(J, b)))
        eNP.append(e(np.linalg.solve(J, b)))
    res_b3.append((k2, np.median(eLU), np.max(eLU), np.median(eQR), np.max(eQR), np.max(eNP)))
    print("  %.1e    %.3e    %.3e     %.2e    %.2e    %.2e    %.2e    %.2e"
          % (t2, k2, k2 * EPS, np.median(eLU), np.max(eLU), np.median(eQR), np.max(eQR), np.max(eNP)))
    if abs(math.log10(t2) - round(math.log10(t2))) < 1e-9 and round(math.log10(t2)) % 2 == 1:
        linhas.append(r"$10^{%d}$ & $%s$ & $%s$ & $%s$ & $%s$ & $%s$ \\" % (
            round(math.log10(t2)), cien(k2, 1), cien(k2 * EPS, 1), cien(np.max(eLU), 1),
            cien(np.max(eQR), 1), cien(np.max(eNP), 1)))
tex["B3"] = linhas
r3 = np.array(res_b3)
ok = r3[:, 0] * EPS < 1e-1
razLU = np.median(r3[ok, 2] / (r3[ok, 0] * EPS))
razQR = np.median(r3[ok, 4] / (r3[ok, 0] * EPS))
print("Mediana de (erro maximo)/(kappa2*eps): LU = %.3f, QR = %.3f" % (razLU, razQR))
fig, ax = plt.subplots(figsize=(6.6, 4.0))
ax.loglog(r3[:, 0], r3[:, 2], "o", ms=4, color="#1f4e79", label="LU com pivotamento (máximo)")
ax.loglog(r3[:, 0], r3[:, 4], "^", ms=4, mfc="none", color="#c00000", label="QR Householder (máximo)")
ax.loglog(r3[:, 0], r3[:, 0] * EPS, "-", color="0.4", lw=1, label="$\\kappa_2\\,\\epsilon_{máq}$")
ax.set_xlabel("$\\kappa_2(J)$")
ax.set_ylabel("erro relativo em $s$ (norma 2)")
ax.legend(fontsize=8)
salva(fig, "eixoB_lu_qr.png")

# ======================================================================
titulo("B4. Passo amortecido: lambda com ||s(lambda)||_2 = Delta (F e J escalados por D)")
DELTA = 0.5
desloc = np.array([0.05, -0.03, 0.02])
print("Configuracao atual theta = (0,4; t2; -0,3 - t2), alvo p_d = p(theta) + %s, Delta = %.1f rad" % (desloc, DELTA))
linhas = []
for t2 in (0.5, 1e-1, 1e-2, 1e-3, 1e-4):
    th = np.array([0.4, t2, -0.3 - t2])
    pd = cinematica_direta(th) + desloc
    Fx = D @ F(th, pd)
    J = D @ jacobiana(th)
    sN = resolve_lu(J, -Fx)
    print("\n  t2 = %g: kappa2(DJ) = %.3e, ||passo de Newton||_2 = %.4e" % (t2, kappa2(J), norma_2(sN)))
    celulas = []
    for raiz in ("bisseccao", "newton", "newton0", "secante", "hibrido"):
        lam, cont, mot = lambda_do_raio(J, Fx, DELTA, raiz=raiz)
        s, _ = passo_amortecido(J, Fx, lam)
        it = cont.get("iteracoes", 0)
        print("    %-10s lambda = %.10g  iteracoes = %3d  aval. phi = %3d  aval. phi' = %3d  ||s|| = %.6f  (%s)"
              % (raiz, lam, it, cont["phi"], cont["dphi"], norma_2(s), mot))
        if mot.startswith("sem raiz"):
            celulas.append("{}")
        elif mot.startswith("NAO"):
            celulas.append("falha")
        else:
            celulas.append("%d" % it)
    lam_b, _, mot_b = lambda_do_raio(J, Fx, DELTA, "bisseccao")
    linhas.append(r"$%s$ & $%s$ & $%s$ & $%s$ & %s \\" % (
        br(t2, 1) if t2 > 0.1 else cien(t2, 0), cien(kappa2(J), 1), cien(norma_2(sN), 2),
        br(lam_b, 4) if lam_b > 0 else "0", " & ".join(celulas)))
tex["B4"] = linhas

# ======================================================================
titulo("B5. Jacobiana transposta: taxa observada x prevista (F e J escalados por D)")
print("eta* = 2/(s_max^2 + s_min^2), taxa prevista (k^2 - 1)/(k^2 + 1), k = kappa2(DJ(theta*))")
print("chute: theta* + (0,05; -0,05; 0,05)")
print("  theta2*   kappa2(DJ)   eta*       taxa prevista   taxa observada   iteracoes")
linhas = []
FD = lambda pd: (lambda t: D @ F(t, pd))
JD = lambda t: D @ jacobiana(t)
for t2 in (1.5, 1.0, 0.5, 0.2, 0.1):
    ref = np.array([0.4, t2, -0.3])
    pd = cinematica_direta(ref)
    sg = sigmas(JD(ref))
    k = sg[0] / sg[-1]
    eta = 2 / (sg[0] ** 2 + sg[-1] ** 2)
    prev = (k ** 2 - 1) / (k ** 2 + 1)
    x, h, mot, it = jacobiana_transposta(FD(pd), JD, ref + np.array([0.05, -0.05, 0.05]), eta,
                                         EPS_N, kmax=200000, guarda_cada=1)
    e = np.array([erro_angular(hh["x"], ref) for hh in h])
    boa = (e > 1e-12) & (e < 1e-3)
    ks_ = np.nonzero(boa)[0]
    obs = (e[ks_[-1]] / e[ks_[0]]) ** (1 / (ks_[-1] - ks_[0])) if len(ks_) > 2 else math.nan
    print("  %-8g  %-10.4f   %.4f     %.6f        %.6f         %d (%s)" % (t2, k, eta, prev, obs, it, mot))
    linhas.append(r"%s & %s & %s & %s & %s & %d \\" % (br(t2, 1), br(k, 2), br(eta, 4), br(prev, 5), br(obs, 5), it))
tex["B5"] = linhas
ref = np.array([0.4, 1.0, -0.3])
pd = cinematica_direta(ref)
sg = sigmas(JD(ref))
for fator in (0.95, 1.05):
    eta = fator * 2 / sg[0] ** 2
    x, h, mot, it = jacobiana_transposta(FD(pd), JD, ref + np.array([0.05, -0.05, 0.05]), eta, EPS_N, kmax=3000)
    print("  theta2* = 1,0 com eta = %.2f x 2/s_max^2 = %.4f: %s em %d iteracoes, ||F|| final = %.2e"
          % (fator, eta, mot, it, h[-1]["normaF"]))

# ======================================================================
titulo("B6. Taxa de sucesso: 300 alvos e chutes sorteados (semente 7)")
print("F e J escalados por D. kmax: Newton e Delta = 50, lambda fixo = 1000, J transposta = 20000.")
print("eta = 0,4 < 2/max(s_max^2) = 0,483 (maior s_max(DJ) em 20000 sorteios: 2,036)")
print("Dois niveis: preciso (||DF||_inf < 1e-10) e pratico (||DF||_inf < 1e-3/l, erro de posicao < 1 mm)")
print("Teste do passo: 1e-10 nos metodos de Newton; desligado na J transposta (ver texto)")
rng = np.random.default_rng(7)
N_MC = 300
alvos = rng.uniform(-math.pi, math.pi, size=(N_MC, 3))
chutes = rng.uniform(-math.pi, math.pi, size=(N_MC, 3))
METODOS = {
    "Newton (LU)": lambda Fs, Js, x0, e: newton_sistema(Fs, Js, x0, e, 50, eps_passo=EPS_N),
    "amortecido, Delta = 0,5": lambda Fs, Js, x0, e: newton_amortecido(Fs, Js, x0, delta=0.5, eps=e, kmax=50,
                                                                       eps_passo=EPS_N),
    "amortecido, lambda = 0,1": lambda Fs, Js, x0, e: newton_amortecido(Fs, Js, x0, lam=0.1, eps=e, kmax=1000,
                                                                        eps_passo=EPS_N),
    "J transposta, eta = 0,4": lambda Fs, Js, x0, e: jacobiana_transposta(Fs, Js, x0, 0.4, e, kmax=20000,
                                                                       guarda_cada=5000, eps_passo=0.0),
}
linhas = []
print("  metodo                     nivel     sucesso   it. mediana   it. maxima   tempo (s)")
for nome, met in METODOS.items():
    celulas = [nome]
    for nivel, e_tol in (("preciso", EPS_N), ("pratico", 1e-3 / ELL)):
        its, sucesso, motivos = [], 0, {}
        t0 = time.perf_counter()
        for th_alvo, x0 in zip(alvos, chutes):
            pd = cinematica_direta(th_alvo)
            out = met(FD(pd), JD, x0, e_tol)
            x, h, mot = out[0], out[1], out[2]
            it = out[3]["iteracoes"] if isinstance(out[3], dict) else out[3]
            if norma_inf(D @ F(x, pd)) < e_tol:
                sucesso += 1
                its.append(it)
            else:
                motivos[mot] = motivos.get(mot, 0) + 1
        dt = time.perf_counter() - t0
        med = np.median(its) if its else math.nan
        mx = max(its) if its else 0
        print("  %-26s %-8s  %3d/%d   %8.0f     %8d     %6.1f   falhas: %s"
              % (nome, nivel, sucesso, N_MC, med, mx, dt, motivos))
        celulas += [r"%d\%%" % round(100 * sucesso / N_MC), "%d" % round(med) if its else "{}",
                    "%d" % mx if its else "{}"]
    linhas.append(" & ".join(celulas) + r" \\")
tex["B6"] = linhas

# ======================================================================
titulo("B7. Perto da fronteira, na fronteira e fora dela (chute geometrico)")
casos = [("theta2* = 1e-2", np.array([0.4, 1e-2, -0.31])),
         ("theta2* = 1e-4", np.array([0.4, 1e-4, -0.3001])),
         ("fronteira (theta2* = 0)", np.array([0.4, 0.0, -0.3]))]
pd_fora = cinematica_direta([0.4, 0.0, -0.3]) + np.array([0.05 * math.cos(0.4), 0.05 * math.sin(0.4), 0.0])
linhas = []
curvas = {}
for nome, ref in casos + [("fora (||w|| = 1,85)", None)]:
    pd = cinematica_direta(ref) if ref is not None else pd_fora
    x0 = chute_geometrico(pd)
    print("\n  %s: ||w|| = %.4f" % (nome, float(np.hypot(*punho(pd)))))
    resultados = {
        "Newton": newton_sistema(FD(pd), JD, x0, EPS_N, 50),
        "Delta = 0,5": newton_amortecido(FD(pd), JD, x0, delta=0.5, eps=EPS_N, kmax=50),
        "lambda = 0,1": newton_amortecido(FD(pd), JD, x0, lam=0.1, eps=EPS_N, kmax=1000),
        "JT": jacobiana_transposta(FD(pd), JD, x0, 0.4, EPS_N, kmax=20000),
    }
    celulas = []
    for met, out in resultados.items():
        x, h, mot = out[0], out[1], out[2]
        it = out[3]["iteracoes"] if isinstance(out[3], dict) else out[3]
        eF = norma_inf(F(x, pd))
        e = erro_angular(x, ref) if ref is not None else math.nan
        print("    %-13s it = %5d  motivo = %-8s  ||F||_inf = %.2e  erro theta = %.2e  theta = %s"
              % (met, it, mot, eF, e, np.round(x, 5)))
        celulas.append("%d (%s)" % (it, {"resíduo": "r", "passo": "p", "kmax": "k"}.get(mot, mot)))
        celulas.append("$%s$" % cien(eF, 1))
        if nome == "theta2* = 1e-2":
            curvas[met] = (np.array([hh["k"] for hh in h]), np.array([hh["normaF"] for hh in h]))
    linhas.append(r"%s & %s \\" % (nome, " & ".join(celulas)))
tex["B7"] = linhas

fig, ax = plt.subplots(figsize=(6.6, 4.0))
cores = {"Newton": "#1f4e79", "Delta = 0,5": "#c55a11", "lambda = 0,1": "#548235", "JT": "#7030a0"}
rot = {"Newton": "Newton", "Delta = 0,5": "amortecido, $\\Delta = 0{,}5$",
       "lambda = 0,1": "amortecido, $\\lambda = 0{,}1$", "JT": "Jacobiana transposta"}
for met, (k, nf) in curvas.items():
    ax.loglog(k + 1, np.maximum(nf, 1e-17), "-", color=cores[met], label=rot[met])
ax.set_xlabel("iteração $k + 1$")
ax.set_ylabel("$\\|D\\,F(\\theta^{(k)})\\|_\\infty$")
ax.set_title("Alvo com $\\theta_2^* = 10^{-2}$")
ax.legend(fontsize=8)
salva(fig, "eixoB_metodos.png")

titulo("Linhas para as tabelas do relatorio")
for nome, ls in tex.items():
    print("== %s" % nome)
    for l in ls:
        print(l)
