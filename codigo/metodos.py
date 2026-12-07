"""Funções numéricas do projeto final de Cálculo Numérico.

Quase tudo aqui veio das aulas ou dos TCs. O comentário de cada função diz
de onde ela saiu:

  norma_inf, norma_2 ........ aula de Normas Vetoriais (slides 5 e 7), TC2
  retro_substituicao ......... Sistemas Lineares, slide 7
  lu_fatora, lu_resolve ...... Sistemas Lineares, slides 14, 18 e 19: é a
                               gauss_pivoteamento do TC2/TC4 guardando os
                               multiplicadores (LU "de graça", slide 19)
  gauss_pivoteamento ......... TC4 (função resolve do TC3), sem mudanças
  minimos_quadrados .......... TC4 (equações normais X^T X a = X^T y)
  qr_householder, qr_resolve . novas, Golub e Van Loan (2013), seção 5.2
  passo_amortecido ........... novo, Wampler (1986) e Buss (2004)
  jacobiana_discreta ......... TC2, slide 20 de sistemas não lineares
  newton_sistema ............. TC2 (adaptado do livro da UFRGS) com os
                               slides 9, 12, 13 e 25 de sistemas não lineares
  estima_ordem ............... reta de mínimos quadrados do TC3/TC4 em
                               log e_(k+1) = log C + p log e_k
  euler_traj, rk4_traj ....... código do slide 14 da aula de EDOs (TC4),
                               guardando todos os pontos
  simpson .................... TC4 (aula de integração de 27/10)
  diferencas_divididas,
  avalia_newton .............. TC3 (aula de interpolação, slides 17 a 24)
  nos_chebyshev .............. aula de interpolação, slide 34
  resolve_exato .............. Gauss em frações exatas, só para referência

Bissecção, Newton e secante escalares estão em zeros_tc1.py, que é o
metodos.py do TC1 copiado sem nenhuma mudança.
"""
import math
from fractions import Fraction

import numpy as np

EPS = np.finfo(np.float64).eps


# ---------------------------------------------------------------- normas

def norma_inf(v):
    """||v||_inf = max |v_i| (Normas Vetoriais, slide 7)."""
    return float(np.max(np.abs(np.asarray(v, dtype=np.float64))))


def norma_inf_matriz(A):
    """Norma do máximo induzida para matrizes: maior soma de |a_ij| numa
    linha. É a mesma conta do critério das linhas (Sistemas Lineares,
    slide 30) e vale ||A x||_inf <= ||A||_inf ||x||_inf."""
    return float(np.max(np.sum(np.abs(np.asarray(A, dtype=np.float64)), axis=1)))


def norma_2(v):
    """||v||_2 = raiz(v^T v) (Normas Vetoriais, slide 5)."""
    v = np.asarray(v, dtype=np.float64)
    return float(math.sqrt(v @ v))


def _copia_float(A, dtype=None):
    """Cópia de A em ponto flutuante. Mantém float32 se A já for float32
    (usado na calibração em precisão simples); o resto vira float64."""
    A = np.asarray(A)
    if dtype is None:
        dtype = A.dtype if A.dtype in (np.float32, np.float64) else np.float64
    return np.array(A, dtype=dtype)


# ------------------------------------------------------ sistemas lineares

class PivoNulo(ZeroDivisionError):
    """Pivô exatamente zero na eliminação (Sistemas Lineares, slide 16)."""


def retro_substituicao(U, c):
    """Resolve U x = c com U triangular superior (Sistemas Lineares, slide 7)."""
    U = np.asarray(U)
    n = len(c)
    x = np.zeros(n, dtype=U.dtype)
    for i in range(n - 1, -1, -1):
        x[i] = (c[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def subst_direta(L, c, diag_unitaria=False):
    """Resolve L y = c com L triangular inferior, de cima para baixo."""
    L = np.asarray(L)
    n = len(c)
    y = np.zeros(n, dtype=L.dtype)
    for i in range(n):
        s = c[i] - L[i, :i] @ y[:i]
        y[i] = s if diag_unitaria else s / L[i, i]
    return y


def lu_fatora(A, pivotar=True):
    """Eliminação de Gauss guardando os multiplicadores m_ik no lugar dos
    zeros que eles criam (Sistemas Lineares, slide 19). No fim, o triângulo
    de cima de LU é U e o de baixo (sem a diagonal) é L, com A[p] = L U.

    Com pivotar=True, antes da etapa k traz para a linha k o maior |a_ik|,
    i >= k (pivotamento parcial, slide 18), e então |m_ik| <= 1.
    Com pivotar=False é a eliminação "pura" do slide 14. Ela só para se o
    pivô for EXATAMENTE zero: queremos ver o que acontece com pivô pequeno,
    que é o caso do slide 16 (o algoritmo não falha, devolve lixo).

    Devolve (LU, p)."""
    LU = _copia_float(A)
    n = LU.shape[0]
    p = np.arange(n)
    for k in range(n - 1):
        if pivotar:
            q = k + int(np.argmax(np.abs(LU[k:, k])))
            if q != k:
                LU[[k, q]] = LU[[q, k]]
                p[[k, q]] = p[[q, k]]
        if LU[k, k] == 0:
            raise PivoNulo("pivô nulo na etapa %d" % (k + 1))
        for i in range(k + 1, n):
            m = LU[i, k] / LU[k, k]
            LU[i, k] = m                       # guarda o multiplicador
            LU[i, k + 1:] = LU[i, k + 1:] - m * LU[k, k + 1:]
    if LU[n - 1, n - 1] == 0:
        raise PivoNulo("pivô nulo na etapa %d" % n)
    return LU, p


def lu_resolve(LU, p, b):
    """Com A[p] = L U: L y = b[p] (substituição direta) e U x = y
    (retrossubstituição). Custa ~2n^2 por vetor b (slide 19)."""
    b = np.asarray(b, dtype=LU.dtype)[p]
    y = subst_direta(LU, b, diag_unitaria=True)
    return retro_substituicao(LU, y)


def resolve_lu(A, b, pivotar=True):
    LU, p = lu_fatora(A, pivotar)
    return lu_resolve(LU, p, b)


def fator_crescimento(A):
    """max|u_ij| / max|a_ij| da eliminação SEM pivotamento. Mede quanto os
    números cresceram durante a eliminação (multiplicadores grandes)."""
    LU, _ = lu_fatora(A, pivotar=False)
    U = np.triu(LU)
    return float(np.max(np.abs(U)) / np.max(np.abs(A)))


def gauss_pivoteamento(A, b):
    """Resolve A x = b por eliminação de Gauss com pivoteamento parcial,
    seguida de retrossubstituição (slides 14 e 18 de sistemas lineares).
    É a função do TC4 (resolve do TC3). Só mudamos a cópia: agora ela
    mantém float32 quando A vem em float32, para o Eixo D."""
    A = _copia_float(A)
    b = np.array(b, dtype=A.dtype)
    n = len(b)

    # eliminação: zera os elementos abaixo da diagonal, coluna por coluna
    for k in range(n - 1):
        # pivoteamento parcial: traz para a linha k o maior |A[i, k]|, i >= k
        p = k + np.argmax(np.abs(A[k:, k]))
        if A[p, k] == 0:
            raise ValueError("matriz singular")
        if p != k:
            A[[k, p]] = A[[p, k]]
            b[[k, p]] = b[[p, k]]
        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]        # multiplicador, |m| <= 1
            A[i, k:] = A[i, k:] - m * A[k, k:]
            b[i] = b[i] - m * b[k]
    if A[n - 1, n - 1] == 0:
        raise ValueError("matriz singular")

    # retrossubstituição
    x = np.zeros(n, dtype=A.dtype)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x


def minimos_quadrados(X, y):
    """Monta as equações normais X^T X a = X^T y e resolve com Gauss (TC4).
    Faz as contas na precisão de X (float32 ou float64)."""
    X = _copia_float(X)
    y = np.asarray(y, dtype=X.dtype)
    return gauss_pivoteamento(X.T @ X, X.T @ y)


def resolve_exato(A, b):
    """Resolve A x = b em aritmética racional exata (fractions.Fraction).
    Fraction(float) converte o número de máquina sem arredondar nada, então
    o resultado é a solução exata do sistema que está na memória. Usamos só
    como referência para medir o erro dos outros métodos."""
    n = len(b)
    M = [[Fraction(float(A[i][j])) for j in range(n)] + [Fraction(float(b[i]))]
         for i in range(n)]
    for k in range(n):
        q = next(i for i in range(k, n) if M[i][k] != 0)
        M[k], M[q] = M[q], M[k]
        for i in range(k + 1, n):
            m = M[i][k] / M[k][k]
            for j in range(k, n + 1):
                M[i][j] -= m * M[k][j]
    x = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / M[i][i]
    return np.array([float(v) for v in x])


# ------------------------------------------------- fatoração QR (Householder)

def qr_householder(A):
    """Fatoração QR por reflexões de Householder (Golub e Van Loan, 2013).

    Na coluna k, a reflexão H = I - beta v v^T leva x = R[k:, k] em
    (-sinal(x_0) ||x||, 0, ..., 0). O sinal é escolhido para não haver
    cancelamento em v_0 = x_0 + sinal(x_0) ||x||. Q não é formada: guardamos
    os pares (v, beta) e aplicamos as reflexões no vetor quando precisar.

    Devolve (reflexoes, R), com R do mesmo tamanho de A."""
    R = _copia_float(A)
    m, n = R.shape
    reflexoes = []
    for k in range(min(n, m - 1)):
        x = R[k:, k]
        nx = np.sqrt(x @ x)
        if nx == 0:
            continue                       # coluna já zerada
        v = x.copy()
        sinal = 1.0 if x[0] >= 0 else -1.0
        v[0] = v[0] + sinal * nx
        beta = 2.0 / (v @ v)
        R[k:, k:] = R[k:, k:] - beta * np.outer(v, v @ R[k:, k:])
        R[k + 1:, k] = 0.0                 # o que sobrou é arredondamento
        reflexoes.append((k, v, beta))
    return reflexoes, R


def qr_aplica_Qt(reflexoes, b):
    """Calcula Q^T b aplicando as reflexões em ordem."""
    c = np.array(b)
    for k, v, beta in reflexoes:
        c[k:] = c[k:] - beta * v * (v @ c[k:])
    return c


def qr_resolve(A, b):
    """Resolve A x = b (A quadrada) ou o problema de mínimos quadrados
    min ||A x - b||_2 (A com mais linhas que colunas) por QR:
    R x = (Q^T b)[:n], sem formar A^T A."""
    reflexoes, R = qr_householder(A)
    n = R.shape[1]
    c = qr_aplica_Qt(reflexoes, np.asarray(b, dtype=R.dtype))
    return retro_substituicao(R[:n, :n], c[:n])


def passo_amortecido(J, F, lam):
    """Passo de Levenberg-Marquardt (mínimos quadrados amortecidos):
        (J^T J + lam^2 I) s = -J^T F,
    resolvido como o problema de mínimos quadrados
        [J; lam I] s ~ [-F; 0]
    por QR, sem formar J^T J. Como [J; lam I] = Q R, vale
    J^T J + lam^2 I = R^T R, e devolvemos R para a derivada de ||s(lam)||.
    Devolve (s, R)."""
    J = np.asarray(J, dtype=np.float64)
    n = J.shape[1]
    A = np.vstack([J, lam * np.eye(n)])
    b = np.concatenate([-np.asarray(F, dtype=np.float64), np.zeros(n)])
    reflexoes, R = qr_householder(A)
    c = qr_aplica_Qt(reflexoes, b)
    Rn = R[:n, :n]
    return retro_substituicao(Rn, c[:n]), Rn


def derivada_norma_passo(Rn, s, lam):
    """d||s(lam)||_2 / d lam. Derivando (J^T J + lam^2 I) s = -J^T F:
        s'(lam) = -2 lam (J^T J + lam^2 I)^(-1) s = -2 lam (R^T R)^(-1) s,
    que sai com uma substituição direta (R^T z = s) e uma retrossubstituição
    (R w = z) usando o R que já foi calculado. Então
        d||s||/d lam = s^T s' / ||s||."""
    ns = norma_2(s)
    if ns == 0 or not math.isfinite(ns):
        return 0.0                         # passo nulo: a curva está "deitada"
    z = subst_direta(Rn.T, s)
    w = retro_substituicao(Rn, z)
    ds = -2.0 * lam * w
    return float(s @ ds) / ns


def newton_salvaguardado(f, df, a, b, eps=1e-10, max_iter=100):
    """Newton com salvaguarda: versão simplificada do método híbrido
    bissecção + Newton que descrevemos no TC1. A aula de zeros de funções
    compara a bissecção (convergência garantida, ordem 1) com Newton
    (ordem 2, sem garantia) nos slides 14 e 15. Mantém um intervalo [a, b]
    com f(a) f(b) < 0. A cada passo tenta Newton; se a derivada for nula ou
    o novo ponto cair fora de [a, b], usa o ponto médio. Depois atualiza o
    intervalo pela troca de sinal, como na bissecção. Para com
    |x_(k+1) - x_k| < eps ou |f| < eps.
    Devolve (x, iteracoes, aval_f, aval_df, passos_de_bisseccao)."""
    fa = f(a)
    nf, ndf, nbis = 1, 0, 0
    x = b
    fx = f(x)
    nf += 1
    for k in range(1, max_iter + 1):
        d = df(x)
        ndf += 1
        x_novo = x - fx / d if d != 0 else math.nan
        if not (math.isfinite(x_novo) and min(a, b) < x_novo < max(a, b)):
            x_novo = a + (b - a) / 2
            nbis += 1
        f_novo = f(x_novo)
        nf += 1
        if (fa > 0) != (f_novo > 0):
            b = x_novo
        else:
            a, fa = x_novo, f_novo
        if abs(x_novo - x) < eps or abs(f_novo) < eps:
            return x_novo, k, nf, ndf, nbis
        x, fx = x_novo, f_novo
    return x, max_iter, nf, ndf, nbis


# ------------------------------------------------- sistemas não lineares

def jacobiana_discreta(F, x, h=1e-8, Fx=None):
    """Newton discretizado (slide 20 de sistemas não lineares, TC2):
    J_ij ~ (f_i(x + h e_j) - f_i(x)) / h. Custa n avaliações extras de F."""
    x = np.asarray(x, dtype=np.float64)
    if Fx is None:
        Fx = F(x)
    n = len(x)
    J = np.zeros((len(Fx), n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        J[:, j] = (F(x + e) - Fx) / h
    return J


def newton_sistema(F, J, x0, eps=1e-10, kmax=50, metodo="lu", pivotar=True,
                   h=None, congelar=False, fator=None, eps_passo=None):
    """Método de Newton para F(x) = 0 (slides 9 e 12 de sistemas não
    lineares). A cada iteração resolve J(x^(k)) s = -F(x^(k)) sem inverter J
    (slide 13) e faz x^(k+1) = x^(k) + s.

    Critérios de parada (slides 12 e 25 e TC2): ||F(x^(k))||_inf < eps,
    ||s^(k)||_inf < eps ou k = kmax, o que acontecer primeiro. Se
    'eps_passo' for dado, ele substitui eps no teste do passo (0 desliga).

    metodo   : "lu" (nossa LU, com ou sem pivotamento) ou "qr" (Householder)
    h        : se não for None, usa a Jacobiana discreta com esse passo
    congelar : fatora a Jacobiana só uma vez e reaproveita a fatoração em
               todas as iterações (slide 19: fatorar uma vez, resolver
               para vários b). Se 'fator' vier pronto, nem essa vez.

    Devolve (x, hist, motivo, info). hist[k] tem k, x, normaF e normaS.
    info tem o número de iterações, fatorações e avaliações de F e de J, e
    o último fator usado (para reaproveitar num próximo ponto)."""
    x = np.array(x0, dtype=np.float64)
    tol_s = eps if eps_passo is None else eps_passo
    info = dict(iteracoes=0, fatoracoes=0, aval_F=0, aval_J=0, fator=fator)
    Fx = F(x)
    info["aval_F"] += 1
    hist = []
    for k in range(kmax + 1):
        nF = norma_inf(Fx)
        hist.append(dict(k=k, x=x.copy(), normaF=nF, normaS=math.nan))
        info["iteracoes"] = k
        if not (np.all(np.isfinite(x)) and math.isfinite(nF)):
            return x, hist, "valor não finito", info
        if nF < eps:
            return x, hist, "resíduo", info
        if k == kmax:
            return x, hist, "kmax", info
        if info["fator"] is None or not congelar:
            if h is None:
                Jx = J(x)
                info["aval_J"] += 1
            else:
                Jx = jacobiana_discreta(F, x, h, Fx)
                info["aval_F"] += len(x)
            try:
                if metodo == "lu":
                    info["fator"] = ("lu", lu_fatora(Jx, pivotar))
                else:
                    info["fator"] = ("qr", qr_householder(Jx))
            except PivoNulo:
                return x, hist, "pivô nulo", info
            info["fatoracoes"] += 1
        tipo, fat = info["fator"]
        if tipo == "lu":
            s = lu_resolve(fat[0], fat[1], -Fx)
        else:
            reflexoes, R = fat
            s = retro_substituicao(R, qr_aplica_Qt(reflexoes, -Fx))
        hist[-1]["normaS"] = norma_inf(s)
        x = x + s
        Fx = F(x)
        info["aval_F"] += 1
        if norma_inf(s) < tol_s:
            hist.append(dict(k=k + 1, x=x.copy(), normaF=norma_inf(Fx),
                             normaS=math.nan))
            info["iteracoes"] = k + 1
            return x, hist, "passo", info
    return x, hist, "kmax", info


def lambda_do_raio(J, Fx, delta, raiz="bisseccao", eps=1e-10):
    """Escolhe lambda >= 0 com ||s(lambda)||_2 = delta (passo máximo delta),
    resolvendo phi(lambda) = ||s(lambda)||_2 - delta = 0 com as funções do
    TC1 (zeros_tc1.py, sem mudanças). Se o passo de Newton já cabe no raio
    (||s(0)|| <= delta), a raiz não existe e usamos lambda = 0.

    Para a bissecção, o intervalo é [0, lam_max] com
    lam_max = raiz(||J^T F|| / delta): como ||s(lam)|| <= ||J^T F|| / lam^2,
    em lam_max o passo já é menor que delta e phi troca de sinal.
    Devolve (lambda, número de avaliações de phi, motivo)."""
    import zeros_tc1 as z

    cont = {"phi": 0, "dphi": 0}

    def phi(lam):
        cont["phi"] += 1
        with np.errstate(all="ignore"):     # lambda enorme: o TC1 trata inf/nan
            s, _ = passo_amortecido(J, Fx, lam)
            return norma_2(s) - delta

    def dphi(lam):
        cont["dphi"] += 1
        with np.errstate(all="ignore"):
            s, Rn = passo_amortecido(J, Fx, lam)
            return derivada_norma_passo(Rn, s, lam)

    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            s0, _ = passo_amortecido(J, Fx, 0.0)
            n0 = norma_2(s0)
    except ZeroDivisionError:
        n0 = math.inf
    if not math.isfinite(n0) or math.isnan(n0):
        n0 = math.inf
    if n0 <= delta:
        return 0.0, cont, "sem raiz: passo de Newton cabe no raio"
    lam_max = math.sqrt(norma_2(np.asarray(J).T @ Fx) / delta)
    if raiz == "bisseccao":
        lam, hist = z.bisseccao(phi, 0.0, lam_max, eps=eps, max_iter=200)
    elif raiz == "newton":
        lam, hist = z.newton(phi, dphi, lam_max, eps=eps, max_iter=100)
    elif raiz == "newton0":                    # partindo de lambda = 0
        lam, hist = z.newton(phi, dphi, 0.0, eps=eps, max_iter=100)
    elif raiz == "hibrido":                    # slide 15: Newton com salvaguarda
        lam, it, nf, ndf, nbis = newton_salvaguardado(phi, dphi, 0.0, lam_max, eps, 100)
        cont["iteracoes"] = it
        cont["bisseccoes"] = nbis
        return abs(lam), cont, "híbrido (%d passos de bissecção)" % nbis
    else:                                      # secante com x0 = lam_max/2, x1 = lam_max
        lam, hist = z.secante(phi, lam_max / 2, lam_max, eps=eps, max_iter=100)
    r = z.resumo(hist)
    cont["iteracoes"] = r["iteracoes"]
    return abs(lam), cont, r["motivo"] if r["convergiu"] else "NAO convergiu: " + r["motivo"]


def newton_amortecido(F, J, x0, lam=None, delta=None, eps=1e-10, kmax=50, raiz="hibrido",
                      eps_passo=None):
    """Newton com passo amortecido (Levenberg-Marquardt / mínimos quadrados
    amortecidos, Wampler 1986, Nakamura e Hanafusa 1986, Buss 2004):
        x^(k+1) = x^(k) + s,   (J^T J + lam^2 I) s = -J^T F.
    Com 'lam' fixo é o método de mínimos quadrados amortecidos clássico.
    Com 'delta', lambda é escolhido a cada iteração para o passo ter
    ||s||_2 = delta (ou lambda = 0 quando o passo de Newton já é menor).
    Mesmos critérios de parada do newton_sistema."""
    x = np.array(x0, dtype=np.float64)
    tol_s = eps if eps_passo is None else eps_passo
    hist = []
    info = dict(iteracoes=0, aval_phi=0, lambdas=[])
    Fx = F(x)
    for k in range(kmax + 1):
        nF = norma_inf(Fx)
        hist.append(dict(k=k, x=x.copy(), normaF=nF, normaS=math.nan))
        info["iteracoes"] = k
        if not (np.all(np.isfinite(x)) and math.isfinite(nF)):
            return x, hist, "valor não finito", info
        if nF < eps:
            return x, hist, "resíduo", info
        if k == kmax:
            return x, hist, "kmax", info
        Jx = J(x)
        if delta is not None:
            lam_k, cont, _ = lambda_do_raio(Jx, Fx, delta, raiz)
            info["aval_phi"] += cont["phi"]
        else:
            lam_k = lam
        info["lambdas"].append(lam_k)
        s, _ = passo_amortecido(Jx, Fx, lam_k)
        hist[-1]["normaS"] = norma_inf(s)
        x = x + s
        Fx = F(x)
        if norma_inf(s) < tol_s:
            hist.append(dict(k=k + 1, x=x.copy(), normaF=norma_inf(Fx), normaS=math.nan))
            info["iteracoes"] = k + 1
            return x, hist, "passo", info
    return x, hist, "kmax", info


def jacobiana_transposta(F, J, x0, eta, eps=1e-10, kmax=20000, guarda_cada=1,
                         eps_passo=None):
    """Método da Jacobiana transposta: x^(k+1) = x^(k) - eta J^T F(x^(k)).
    É uma iteração de ponto fixo x = G(x) (slide 22 de sistemas não
    lineares) com G(x) = x - eta J^T F, que não resolve sistema linear.
    Para na mesma regra do Newton (resíduo, passo ou kmax). Como a
    convergência é lenta, o passo fica pequeno muito antes do resíduo:
    eps_passo = 0 desliga o teste do passo."""
    x = np.array(x0, dtype=np.float64)
    tol_s = eps if eps_passo is None else eps_passo
    hist = []
    Fx = F(x)
    for k in range(kmax + 1):
        nF = norma_inf(Fx)
        if k % guarda_cada == 0 or nF < eps or k == kmax:
            hist.append(dict(k=k, x=x.copy(), normaF=nF))
        if not (np.all(np.isfinite(x)) and math.isfinite(nF)):
            return x, hist, "valor não finito", k
        if nF < eps:
            return x, hist, "resíduo", k
        if k == kmax:
            return x, hist, "kmax", k
        s = -eta * (J(x).T @ Fx)
        x = x + s
        Fx = F(x)
        if norma_inf(s) < tol_s:
            hist.append(dict(k=k + 1, x=x.copy(), normaF=norma_inf(Fx)))
            return x, hist, "passo", k + 1
    return x, hist, "kmax", kmax


def estima_ordem(erros):
    """Ordem de convergência por mínimos quadrados: ajusta a reta
        log10 e_(k+1) = log10 C + p log10 e_k
    aos pares (e_k, e_(k+1)) com a função minimos_quadrados do TC4.
    Devolve (p, C)."""
    e = np.asarray(erros, dtype=np.float64)
    X = np.column_stack([np.ones(len(e) - 1), np.log10(e[:-1])])
    y = np.log10(e[1:])
    a = minimos_quadrados(X, y)
    return float(a[1]), float(10 ** a[0])


# -------------------------------------------------------------- EDOs
# Mesmo código do slide 14 da aula de EDOs (e do TC4), só que guardando
# todos os pontos, para medir a deriva ao longo da trajetória.

def euler_traj(f, t0, y0, h, n):
    t, y = t0, np.array(y0, dtype=np.float64)
    ts, ys = [t], [y.copy()]
    for i in range(n):
        y = y + h * f(t, y)
        t = t0 + (i + 1) * h
        ts.append(t)
        ys.append(y.copy())
    return np.array(ts), np.array(ys)


def rk4_traj(f, t0, y0, h, n):
    t, y = t0, np.array(y0, dtype=np.float64)
    ts, ys = [t], [y.copy()]
    for i in range(n):
        k1 = f(t, y)
        k2 = f(t + h / 2, y + h / 2 * k1)
        k3 = f(t + h / 2, y + h / 2 * k2)
        k4 = f(t + h, y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = t0 + (i + 1) * h
        ts.append(t)
        ys.append(y.copy())
    return np.array(ts), np.array(ys)


# --------------------------------------------------------- integração

def simpson(y, h):
    """Regra de Simpson (1/3) composta do TC4. Precisa de n par (número
    ímpar de pontos). Pesos 1, 4, 2, 4, ..., 2, 4, 1, tudo vezes h/3."""
    y = np.asarray(y, float)
    n = len(y) - 1
    if n % 2 != 0:
        raise ValueError("Simpson 1/3 precisa de um número par de subintervalos")
    return h / 3 * (y[0] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2:-1:2]) + y[-1])


# -------------------------------------------------------- interpolação

def diferencas_divididas(x, y):
    """Tabela de diferenças divididas do TC3 (slides 17 a 24 de
    interpolação). tabela[i, k] = f[x_(i-k), ..., x_i]; os coeficientes da
    forma de Newton ficam na diagonal."""
    x = np.asarray(x, float)
    n = len(x)
    tabela = np.zeros((n, n))
    tabela[:, 0] = y
    for k in range(1, n):
        for i in range(k, n):
            tabela[i, k] = ((tabela[i, k - 1] - tabela[i - 1, k - 1])
                            / (x[i] - x[i - k]))
    return tabela


def avalia_newton(c, x_nos, x):
    """Avalia a forma de Newton como no esquema de Horner (TC3)."""
    x = np.asarray(x, float)
    p = np.full_like(x, c[-1])
    for k in range(len(c) - 2, -1, -1):
        p = p * (x - x_nos[k]) + c[k]
    return p


def nos_chebyshev(n, a=-1.0, b=1.0):
    """x_i = cos((2i + 1) pi / (2n + 2)), i = 0..n (interpolação, slide 34),
    levados de [-1, 1] para [a, b]. Devolvidos em ordem crescente."""
    i = np.arange(n + 1)
    x = np.cos((2 * i + 1) * np.pi / (2 * n + 2))
    return np.sort((a + b) / 2 + (b - a) / 2 * x)
