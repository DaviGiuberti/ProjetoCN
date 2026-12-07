"""Caso de validação obrigatório: o Newton do grupo tem de reproduzir a
solução analítica, nos dois ramos, num conjunto de poses de teste.

Rode com:  python codigo/validacao.py   (grava saida_validacao.txt)
"""
import math

import numpy as np
import matplotlib.pyplot as plt

from metodos import newton_sistema, norma_inf
from robo import (F, jacobiana, ik_analitica, alcancavel, erro_angular,
                  pontos_do_braco, det_jacobiana, punho, L_NOM)
from util import grava_saida, titulo, salva, br, cien, VIRGULA

grava_saida("saida_validacao.txt")

EPS, KMAX = 1e-10, 50

POSES = [  # (x_d, y_d, phi_d), em metros e radianos
    (1.2, 0.8, math.pi / 4),
    (0.5, 1.4, math.pi / 2),
    (-0.9, 0.9, 3 * math.pi / 4),
    (1.5, 0.0, 0.0),
    (0.3, -1.2, -math.pi / 2),
    (1.0, 1.0, 0.0),
    (2.5, 0.0, 0.0),          # fora do espaço de trabalho, de propósito
]

def chute_generico(pd, ramo):
    """Primeira tentativa: o mesmo chute para todas as poses."""
    return [0.0, ramo * math.pi / 2, 0.0]


def chute_geometrico(pd, ramo):
    """Segunda tentativa: aponta o braço para o punho, dobra o cotovelo
    90 graus para o lado do ramo e acerta a orientação com t3."""
    w = punho(pd)
    a = math.atan2(w[1], w[0])
    return [a, ramo * math.pi / 2, pd[2] - a - ramo * math.pi / 2]


def ramo_de(theta):
    """+1 ou -1 conforme o sinal de sen(t2) (t2 pode ter dado voltas)."""
    return +1 if math.sin(theta[1]) > 0 else -1


linhas_tex = []
for nome, chute in (("chute generico theta0 = (0, ramo*pi/2, 0)", chute_generico),
                    ("chute geometrico theta0 = (atan2(wy, wx), ramo*pi/2, phi - ...)", chute_geometrico)):
    titulo("Validação com %s; eps = %g; kmax = %d" % (nome, EPS, KMAX))
    print("dif = max_i |theta_i(Newton) - theta_i(analitica)|, descontando voltas de 2 pi\n")
    pior, falhas, its = 0.0, 0, []
    for i, pd in enumerate(POSES, start=1):
        pd = np.array(pd)
        ok, r = alcancavel(pd)
        print("Pose %d: p_d = (%.3f, %.3f, %.4f)  ||w|| = %.4f  alcancavel = %s"
              % (i, pd[0], pd[1], pd[2], r, ok))
        if not ok:
            print("   a solucao analitica devolve None (cos t2 fora de [-1, 1])")
            x, hist, motivo, info = newton_sistema(lambda t: F(t, pd), jacobiana,
                                                   chute(pd, +1), EPS, KMAX)
            print("   Newton: motivo = %s, %d iteracoes, ||F||_inf final = %.3e"
                  % (motivo, info["iteracoes"], hist[-1]["normaF"]))
            if chute is chute_geometrico:
                linhas_tex.append(r"%d & $(%s;\ %s;\ %s)$ & {} & \multicolumn{3}{c}{fora do espaço de trabalho} & %d & {} \\"
                                  % (i, br(pd[0], 1), br(pd[1], 1), br(pd[2], 4), info["iteracoes"]))
            continue
        for ramo in (+1, -1):
            ta = ik_analitica(pd, ramo)
            res_a = norma_inf(F(ta, pd))
            x, hist, motivo, info = newton_sistema(lambda t: F(t, pd), jacobiana,
                                                   chute(pd, ramo), EPS, KMAX)
            dif = erro_angular(x, ta)
            certo = (motivo != "kmax") and ramo_de(x) == ramo and dif < 1e-8
            falhas += 0 if certo else 1
            if certo:
                pior = max(pior, dif)
                its.append(info["iteracoes"])
            print("   ramo %+d: analitica = (% .6f, % .6f, % .6f)  ||F(analitica)|| = %.1e"
                  % (ramo, ta[0], ta[1], ta[2], res_a))
            print("            Newton    = (% .6f, % .6f, % .6f)  it = %d  motivo = %s  "
                  "||F|| = %.1e  ramo Newton = %+d  dif = %.2e  det J = %.4f  %s"
                  % (x[0], x[1], x[2], info["iteracoes"], motivo, hist[-1]["normaF"],
                     ramo_de(x), dif, det_jacobiana(ta), "OK" if certo else "<-- FALHOU"))
            if chute is chute_geometrico:
                linhas_tex.append(r"%s & %s & $%+d$ & $%s$ & $%s$ & $%s$ & %d & $%s$ \\" % (
                    str(i) if ramo == 1 else "",
                    r"$(%s;\ %s;\ %s)$" % (br(pd[0], 1), br(pd[1], 1), br(pd[2], 4)) if ramo == 1 else "",
                    ramo, br(ta[0], 6), br(ta[1], 6), br(ta[2], 6), info["iteracoes"], cien(dif)))
    print("\nCasos que falharam (ramo errado ou sem convergencia): %d de 12" % falhas)
    if its:
        print("Nos que deram certo: iteracoes de %d a %d; maior dif = %.2e rad"
              % (min(its), max(its), pior))

titulo("Linhas para a tabela do relatorio")
for l in linhas_tex:
    print(l)

# ------------------------------------------------------------------ figura
fig, eixos = plt.subplots(1, 2, figsize=(10, 4.6))
ax = eixos[0]
cores = {+1: "#1f4e79", -1: "#c55a11"}
for pd, estilo in ((POSES[0], "-"), (POSES[5], "--")):
    for ramo in (+1, -1):
        P = pontos_do_braco(ik_analitica(np.array(pd), ramo))
        ax.plot(P[:, 0], P[:, 1], estilo, color=cores[ramo], lw=2, marker="o", ms=4)
    ax.plot(pd[0], pd[1], "k*", ms=11)
ax.plot([], [], "-", color=cores[+1], label="ramo $\\theta_2 > 0$")
ax.plot([], [], "-", color=cores[-1], label="ramo $\\theta_2 < 0$")
ax.plot([], [], "k*", label="pose desejada")
ax.plot(0, 0, "ks", ms=7)
ax.set_aspect("equal")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title("Poses 1 (linha cheia) e 6 (tracejada)")
ax.legend(loc="lower left", fontsize=8)
ax.xaxis.set_major_formatter(VIRGULA)
ax.yaxis.set_major_formatter(VIRGULA)

# espaço de trabalho com phi fixo: anel do punho deslocado de L3 (cos phi, sen phi)
ax = eixos[1]
fi = np.linspace(0, 2 * np.pi, 400)
for phi, cor in ((0.0, "#1f4e79"), (math.pi / 2, "#c55a11")):
    cx, cy = L_NOM[2] * math.cos(phi), L_NOM[2] * math.sin(phi)
    for r in (L_NOM[0] - L_NOM[1], L_NOM[0] + L_NOM[1]):
        ax.plot(cx + r * np.cos(fi), cy + r * np.sin(fi), color=cor)
    ax.plot([], [], color=cor, label="$\\varphi_d = %s$" % ("0" if phi == 0 else "\\pi/2"))
ax.plot(0, 0, "ks", ms=7)
ax.set_aspect("equal")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title("Espaço de trabalho para $\\varphi_d$ fixo")
ax.legend(loc="lower left", fontsize=8)
ax.xaxis.set_major_formatter(VIRGULA)
ax.yaxis.set_major_formatter(VIRGULA)
salva(fig, "validacao_bracos.png")
