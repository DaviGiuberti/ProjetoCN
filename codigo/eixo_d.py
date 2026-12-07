"""Eixo D: calibração dos comprimentos dos elos por mínimos quadrados.

Como p(theta) é linear em L, cada pose j dá duas linhas de A L ~ b:
    [cos t1, cos t12, cos t123] L = x_j
    [sen t1, sen t12, sen t123] L = y_j

D1  equações normais (Gauss do TC4) x QR (Householder), float32 e float64,
    sem ruído, em função de kappa2(A)
D2  Monte Carlo com ruído gaussiano de desvio-padrão sigma nas medidas
D3  escolha das poses de calibração
D4  sensibilidade: erro de 1 mm nos elos -> posição e cinemática inversa
D5  calibrar e depois posicionar: nominal x calibrado (com e sem encoder)

Rode com:  python codigo/eixo_d.py   (grava saida_eixo_d.txt)
"""
import math

import numpy as np
import matplotlib.pyplot as plt

from metodos import (minimos_quadrados, qr_resolve, qr_householder, retro_substituicao,
                     newton_sistema, newton_amortecido, norma_inf, norma_2, resolve_lu)
from robo import (F, jacobiana, cinematica_direta, ik_analitica, alcancavel, kappa2,
                  erro_angular, L_NOM)
from util import grava_saida, titulo, salva, br, cien, VIRGULA

grava_saida("saida_eixo_d.txt")
L_REAL = np.array([1.003, 0.797, 0.502])     # "verdadeiro" (fabricação e desgaste)
U32 = float(np.finfo(np.float32).eps) / 2     # unidade de arredondamento
U64 = float(np.finfo(np.float64).eps) / 2
SIGMA = 1e-4                                  # 0,1 mm de ruído de medida
tex = {}


def matriz_calibracao(thetas):
    """Empilha as duas linhas de cada pose: A (2N x 3)."""
    linhas = []
    for t1, t2, t3 in thetas:
        a, b, c = t1, t1 + t2, t1 + t2 + t3
        linhas.append([math.cos(a), math.cos(b), math.cos(c)])
        linhas.append([math.sin(a), math.sin(b), math.sin(c)])
    return np.array(linhas)


def poses(rng, N, s):
    """theta1 em [-pi, pi]; theta2 e theta3 em [-s, s] (s pequeno = braço
    quase esticado em todas as poses)."""
    t1 = rng.uniform(-math.pi, math.pi, N)
    t2 = rng.uniform(-s, s, N)
    t3 = rng.uniform(-s, s, N)
    return np.column_stack([t1, t2, t3])


def erro_rel(Lh):
    Lh = np.asarray(Lh, dtype=np.float64)
    return norma_2(Lh - L_REAL) / norma_2(L_REAL)


def resolve_todos(A, b):
    """As quatro combinações pedidas na proposta."""
    with np.errstate(all="ignore"):
        out = {}
        for nome, dt in (("64", np.float64), ("32", np.float32)):
            Ad, bd = A.astype(dt), b.astype(dt)
            try:
                out["EN" + nome] = minimos_quadrados(Ad, bd)
            except ValueError:
                out["EN" + nome] = np.full(3, np.nan)
            out["QR" + nome] = qr_resolve(Ad, bd)
    return out


# ======================================================================
titulo("D1. Equacoes normais x QR, sem ruido (b = A L_real), N = 20 poses")
print("L_real = %s m; u32 = %.2e; u64 = %.2e" % (L_REAL, U32, U64))
print("Erro relativo ||L - L_real||_2 / ||L_real||_2. Tres sorteios por valor de s.")
rng = np.random.default_rng(2024)
espalhamentos = np.logspace(0.5, -7, 31)
reg_d1 = []
for s in espalhamentos:
    for rep in range(3):
        th = poses(rng, 20, s)
        A = matriz_calibracao(th)
        b = A @ L_REAL
        k = kappa2(A)
        res = resolve_todos(A, b)
        reg_d1.append(dict(s=s, kappa=k, **{m: erro_rel(v) for m, v in res.items()}))
reg_d1.sort(key=lambda r: r["kappa"])
print("     s          kappa2(A)    EN float64   QR float64   EN float32   QR float32")
for r in reg_d1[::3]:
    print("  %.2e    %.3e    %.2e     %.2e     %.2e     %.2e"
          % (r["s"], r["kappa"], r["EN64"], r["QR64"], r["EN32"], r["QR32"]))


def limiar(chave, tol):
    """Menor kappa2(A) a partir do qual o erro passa de tol."""
    for r in reg_d1:
        if not (r[chave] <= tol):
            return r["kappa"]
    return math.nan


sing = [r["kappa"] for r in reg_d1 if math.isnan(r["EN32"])]
print("\nGauss do TC4 achou pivo exatamente nulo em A^T A (float32) em %d de %d casos; o primeiro com kappa2(A) = %.2e"
      % (len(sing), len(reg_d1), min(sing) if sing else math.nan))
print("\nMenor kappa2(A) em que o erro relativo passou de 1e-3 (cerca de 1 mm num elo de 1 m):")
linhas = []
for chave, nome in (("EN32", "equações normais, float32"), ("QR32", "QR, float32"),
                    ("EN64", "equações normais, float64"), ("QR64", "QR, float64")):
    l3 = limiar(chave, 1e-3)
    l6 = limiar(chave, 1e-6)
    u = U32 if chave.endswith("32") else U64
    prev = math.sqrt(1e-3 / u) if chave.startswith("EN") else 1e-3 / u
    print("  %-27s erro > 1e-3 a partir de kappa = %.2e (previsao: %.1e)   erro > 1e-6 a partir de kappa = %.2e"
          % (nome, l3, prev, l6))
    linhas.append(r"%s & $%s$ & $%s$ & $%s$ \\" % (nome, cien(l6), cien(l3), cien(prev)))
tex["D1"] = linhas

# ======================================================================
titulo("D2. Monte Carlo: ruido gaussiano sigma = 0,1 mm em x e y, 500 repeticoes por conjunto (semente 7)")
print("Teoria (Golub e Van Loan): Cov(L) = sigma^2 (A^T A)^-1, entao a media de ||dL||_2^2 e")
print("sigma^2 tr((A^T A)^-1) = sigma^2 ||R^-1||_F^2, com R da nossa QR.")
rng = np.random.default_rng(7)
linhas = []
reg_d2 = []
for s in (math.pi, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003):
    th = poses(rng, 20, s)
    A = matriz_calibracao(th)
    b0 = A @ L_REAL
    _, R = qr_householder(A)
    Rinv = np.column_stack([retro_substituicao(R[:3, :3], e) for e in np.eye(3)])
    teo = SIGMA * math.sqrt(np.sum(Rinv ** 2))
    err_qr, err_en = [], []
    for _ in range(500):
        b = b0 + SIGMA * rng.standard_normal(len(b0))
        err_qr.append(norma_2(qr_resolve(A, b) - L_REAL))
        err_en.append(norma_2(minimos_quadrados(A, b) - L_REAL))
    rms_qr = math.sqrt(np.mean(np.square(err_qr)))
    rms_en = math.sqrt(np.mean(np.square(err_en)))
    k = kappa2(A)
    reg_d2.append((k, rms_qr, teo))
    print("  s = %-6.3g kappa2(A) = %9.2f   erro RMS em L: QR = %.3e m, EN = %.3e m   teoria = %.3e m   "
          "max = %.3e m" % (s, k, rms_qr, rms_en, teo, max(err_qr)))
    linhas.append(r"%s & %s & %s & %s & %s \\" % (br(s, 3), br(k, 1), br(rms_qr * 1e3, 4),
                                                   br(teo * 1e3, 4), br(max(err_qr) * 1e3, 4)))
tex["D2"] = linhas

# ======================================================================
titulo("D3. Escolha das poses (N = 20, sigma = 0,1 mm, QR float64, 500 repeticoes, semente 11)")
rng = np.random.default_rng(11)
conjuntos = {}
conjuntos["braco quase esticado (|t2|, |t3| <= 0,05)"] = poses(rng, 20, 0.05)
conjuntos["sorteadas (t1, t2, t3 em [-pi, pi])"] = poses(rng, 20, math.pi)
combos = [(math.pi / 2, math.pi / 2), (math.pi / 2, -math.pi / 2), (-math.pi / 2, math.pi / 2),
          (-math.pi / 2, -math.pi / 2)]
conjuntos["escolhidas (t2, t3 = +-pi/2)"] = np.array(
    [[2 * math.pi * j / 20, *combos[j % 4]] for j in range(20)])
conjuntos["so a base gira (t2 = 0,8 e t3 = -0,5 fixos)"] = np.array(
    [[2 * math.pi * j / 20, 0.8, -0.5] for j in range(20)])
linhas = []
for nome, th in conjuntos.items():
    A = matriz_calibracao(th)
    b0 = A @ L_REAL
    s = np.linalg.svd(A, compute_uv=False)
    k = s[0] / s[-1] if s[-1] > 0 else math.inf
    errs = []
    with np.errstate(all="ignore"):
        for _ in range(500):
            b = b0 + SIGMA * rng.standard_normal(len(b0))
            errs.append(norma_inf(qr_resolve(A, b) - L_REAL))
    rms = math.sqrt(np.mean(np.square(errs)))
    print("  %-45s sigma_min(A) = %.3e  kappa2(A) = %.3e  erro RMS (norma inf) em L = %.3e m"
          % (nome, s[-1], k, rms))
    linhas.append(r"%s & $%s$ & $%s$ & $%s$ \\" % (nome, cien(s[-1]), cien(k), cien(rms * 1e3)))
tex["D3"] = linhas

# ======================================================================
titulo("D4. Sensibilidade: elos errados em dL = (+1, -1, +1) mm")
print("Robo real com L_real = L_nom + dL; o alvo p_d e uma pose que o robo real alcanca com")
print("theta_real = (0,4; theta2; -0,3). O controlador resolve a CI com o modelo nominal L_nom.")
dL = np.array([1e-3, -1e-3, 1e-3])
L_rob = L_NOM + dL
linhas = []
for t2 in (1.2, 0.1, 0.01, 0.001):
    th_real = np.array([0.4, t2, -0.3])
    pd = cinematica_direta(th_real, L_rob)
    alc, r = alcancavel(pd, L_NOM)
    x, hist, motivo, info = newton_sistema(lambda th: F(th, pd, L_NOM), lambda th: jacobiana(th, L_NOM),
                                           th_real, 1e-10, 50)
    conv = norma_inf(F(x, pd, L_NOM)) < 1e-9
    if not conv:
        x2, h2, m2, i2 = newton_amortecido(lambda th: F(th, pd, L_NOM), lambda th: jacobiana(th, L_NOM),
                                           th_real, lam=0.1, eps=1e-10, kmax=1000)
        extra = "; passo amortecido com lambda = 0,1: %s em %d it., ||F|| = %.2e (pose mais proxima)" % (
            m2, i2["iteracoes"], h2[-1]["normaF"])
    else:
        x2, extra = x, ""
    erro_pos = norma_inf((cinematica_direta(x2, L_rob) - pd)[:2])
    erro_ang = erro_angular(x2, th_real)
    dp_dir = norma_inf((cinematica_direta(th_real, L_NOM) - cinematica_direta(th_real, L_rob))[:2])
    Jr = jacobiana(th_real, L_rob)
    from robo import kappa2 as k2
    A1 = matriz_calibracao([th_real])
    pred = norma_inf(resolve_lu(Jr, np.concatenate([A1 @ dL, [0.0]])))
    print("  theta2 = %-6g kappa2(J) = %9.2e  ||w||(modelo nominal) = %.6f  alcancavel no modelo = %s"
          % (t2, k2(Jr), r, alc))
    print("     erro de posicao da cin. direta (mesmos angulos): %.3f mm" % (dp_dir * 1e3))
    print("     CI nominal: Newton %s em %d it. (||F|| = %.1e)%s" % (
        "convergiu" if conv else "NAO convergiu (" + motivo + ")", info["iteracoes"], hist[-1]["normaF"],
        extra))
    print("     erro angular max = %.3e rad (previsao linear ||J^-1 A dL||_inf = %.3e)   "
          "erro de posicao do robo real = %.3f mm" % (erro_ang, pred, erro_pos * 1e3))
    linhas.append(r"%s & $%s$ & %s & %s & $%s$ & $%s$ & %s \\" % (
        br(t2, 3), cien(k2(Jr)), br(dp_dir * 1e3, 3), "sim" if conv else "não (fora do alcance)",
        cien(erro_ang), cien(pred), br(erro_pos * 1e3, 3)))
tex["D4"] = linhas

# ======================================================================
titulo("D5. Calibrar e depois posicionar (200 poses de teste sorteadas, semente 5)")
rng = np.random.default_rng(5)
th_cal = poses(rng, 20, math.pi)
A = matriz_calibracao(th_cal)
b = A @ L_REAL + SIGMA * rng.standard_normal(2 * 20)
L_cal = qr_resolve(A, b)
q = 2 * math.pi / 4096
th_q = q * np.round(th_cal / q)                       # angulos lidos pelo encoder de 12 bits
L_cal_q = qr_resolve(matriz_calibracao(th_q), b)
print("kappa2(A) = %.3f" % kappa2(A))
print("L_nom   = (%.6f, %.6f, %.6f)  erro = %s mm" % (*L_NOM, np.round((L_NOM - L_REAL) * 1e3, 3)))
print("L_cal   = (%.6f, %.6f, %.6f)  erro = %s mm  (angulos exatos)" % (*L_cal, np.round((L_cal - L_REAL) * 1e3, 4)))
print("L_cal_q = (%.6f, %.6f, %.6f)  erro = %s mm  (angulos do encoder)" % (*L_cal_q, np.round((L_cal_q - L_REAL) * 1e3, 4)))
th_teste = poses(rng, 200, math.pi)
linhas = []
for nome, Lm in (("nominal", L_NOM), ("calibrado (ângulos exatos)", L_cal),
                 ("calibrado (ângulos do encoder)", L_cal_q)):
    erros, erros_q, fora = [], [], 0
    for th in th_teste:
        pd = cinematica_direta(th, L_REAL)
        ramo = +1 if math.sin(th[1]) > 0 else -1
        tm = ik_analitica(pd, ramo, Lm)
        if tm is None:
            fora += 1
            continue
        erros.append(norma_inf((cinematica_direta(tm, L_REAL) - pd)[:2]))
        tq = q * np.round(tm / q)                     # o motor so anda em passos de q
        erros_q.append(norma_inf((cinematica_direta(tq, L_REAL) - pd)[:2]))
    erros = np.array(erros) * 1e3
    erros_q = np.array(erros_q) * 1e3
    print("  modelo %-31s erro de posicao: medio = %.4f mm, max = %.4f mm | com angulos de 12 bits: "
          "medio = %.3f mm, max = %.3f mm | poses 'fora do alcance' = %d"
          % (nome, erros.mean(), erros.max(), erros_q.mean(), erros_q.max(), fora))
    linhas.append(r"%s & %s & %s & %s & %s & %d \\" % (nome, br(erros.mean(), 4), br(erros.max(), 4),
                                                      br(erros_q.mean(), 3), br(erros_q.max(), 3), fora))
tex["D5"] = linhas

# ============================================================== figura
fig, eixos = plt.subplots(1, 2, figsize=(11, 4.4))
ax = eixos[0]
ks = np.array([r["kappa"] for r in reg_d1])
for chave, cor, mk, rot in (("EN32", "#c55a11", "o", "eq. normais, float32"), ("QR32", "#c55a11", "s", "QR, float32"),
                            ("EN64", "#1f4e79", "o", "eq. normais, float64"), ("QR64", "#1f4e79", "s", "QR, float64")):
    e = np.array([r[chave] for r in reg_d1])
    ok = np.isfinite(e)
    ax.loglog(ks[ok], np.maximum(e[ok], 1e-18), mk, color=cor, ms=3.5, mfc="white" if mk == "s" else cor,
              label=rot)
    if (~ok).any():
        ax.loglog(ks[~ok], np.full((~ok).sum(), 30.0), "x", color=cor, ms=5,
                  label="eq. normais, float32: pivô nulo")
kk = np.logspace(0, 16, 50)
for u, cor in ((U32, "#c55a11"), (U64, "#1f4e79")):
    ax.loglog(kk, u * kk, "-", color=cor, lw=0.7, alpha=0.6)
    ax.loglog(kk, u * kk ** 2, "--", color=cor, lw=0.7, alpha=0.6)
ax.set_ylim(1e-18, 1e3)
ax.set_xlim(1, 1e9)
ax.set_xlabel("$\\kappa_2(A)$")
ax.set_ylabel("erro relativo em $L$")
ax.set_title("Sem ruído (linha cheia: $u\\,\\kappa$; tracejada: $u\\,\\kappa^2$)", fontsize=10)
ax.legend(fontsize=8, loc="lower right")
ax = eixos[1]
k2s, rms, teo = zip(*reg_d2)
ax.loglog(k2s, np.array(rms) * 1e3, "o", color="#1f4e79", label="Monte Carlo (500 sorteios)")
ax.loglog(k2s, np.array(teo) * 1e3, "-", color="#c55a11", label="$\\sigma\\,\\|R^{-1}\\|_F$")
ax.set_xlabel("$\\kappa_2(A)$")
ax.set_ylabel("erro RMS em $L$ (mm)")
ax.set_title("Ruído de $\\sigma = 0{,}1$ mm nas medidas")
ax.legend(fontsize=8)
salva(fig, "eixoD_calibracao.png")

# ======================================================================
titulo("Linhas para as tabelas do relatorio")
for k, v in tex.items():
    print("==", k)
    for l in v:
        print(l)
