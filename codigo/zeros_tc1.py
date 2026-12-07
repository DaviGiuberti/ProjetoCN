# -*- coding: utf-8 -*-
"""
metodos.py -- TC 1 de Cálculo Numérico (Prof. Leduino / ICT-Unifesp)

Parte 1: implementação dos três métodos de refinamento (Fase II) vistos na aula
"Zeros de Funções": bissecção, Newton-Raphson e secante.

As fórmulas são exatamente as dos slides:

    bissecção  x <- (a + b) / 2, mantendo a metade onde há troca de sinal
    Newton     x_{k+1} = x_k - f(x_k) / f'(x_k)
    secante    x_{k+1} = x_k - f(x_k) * (x_k - x_{k-1}) / (f(x_k) - f(x_{k-1}))

Convenções adotadas no histórico (valem para as três funções)
-------------------------------------------------------------
historico é uma lista de dicionários, um por linha da tabela, com as chaves
obrigatórias "k", "x", "fx", "erro" e mais estas, de apoio:

    "avaliacoes_f"  : quantas vezes f  já foi chamada até aquela linha
    "avaliacoes_df" : quantas vezes f' já foi chamada até aquela linha
    "inicial"       : True nas linhas que são apenas o chute inicial
    "a", "b"        : (só na bissecção) intervalo usado naquela iteração
    "convergiu"     : (só na última linha) True/False
    "motivo"        : (só na última linha) qual critério de parada disparou

k começa em 1 e numera as LINHAS da tabela. Em Newton a linha k=1 é o próprio
x0 e na secante as linhas k=1 e k=2 são x0 e x1 (marcadas com "inicial": True),
de modo que o exemplo do enunciado é reproduzido literalmente:

    >>> raiz, hist = newton(lambda x: x**3 - 9*x + 3,
    ...                     lambda x: 3*x**2 - 9, 0.5)
    >>> {c: hist[2][c] for c in ("k", "x", "fx", "erro")}
    {'k': 3, 'x': 0.3376068376..., 'fx': 1.834...e-05, 'erro': 4.274...e-03}

Use resumo(historico) para extrair o número de iterações (que desconta as
linhas iniciais), as contagens de avaliações e o critério que parou o método.

Critério de parada (obrigatório no enunciado): para quando
|x_{k+1} - x_k| < eps  OU  |f(x_{k+1})| < eps, e sempre respeita max_iter.
Na bissecção o papel de |x_{k+1} - x_k| é feito por (b - a)/2, que além de ser
exatamente a distância entre dois pontos médios consecutivos é uma cota
superior garantida para |x_k - xi| (slide "erro controlado a priori").
"""

import math

__all__ = ["bisseccao", "newton", "secante", "contador", "resumo"]


# --------------------------------------------------------------------------
# Funções auxiliares
# --------------------------------------------------------------------------
def contador(f):
    """Decorator do anexo do enunciado: devolve uma cópia de f que conta
    quantas vezes foi efetivamente chamada (atributo .n do wrapper)."""
    def wrapper(x):
        wrapper.n += 1
        return f(x)
    wrapper.n = 0
    return wrapper


def _linha(k, x, fx, erro, n_f, n_df, inicial=False, **extra):
    """Monta um registro (linha) do histórico."""
    reg = {"k": k, "x": x, "fx": fx, "erro": erro,
           "avaliacoes_f": n_f, "avaliacoes_df": n_df}
    if inicial:
        reg["inicial"] = True
    reg.update(extra)
    return reg


def _motivo(erro, fx, eps):
    """Descreve qual das duas partes do critério combinado disparou."""
    perto_x = erro < eps
    perto_f = abs(fx) < eps
    if perto_x and perto_f:
        return "|dx| < eps e |f(x)| < eps (eps = %g)" % eps
    if perto_x:
        return "|dx| < eps (eps = %g)" % eps
    return "|f(x)| < eps (eps = %g)" % eps


def _finalizar(historico, convergiu, motivo):
    """Carimba na última linha do histórico o desfecho do método."""
    if historico:
        historico[-1]["convergiu"] = convergiu
        historico[-1]["motivo"] = motivo
    return historico


def resumo(historico):
    """Resumo pronto para relatório a partir de um histórico.

    Devolve dicionário com iteracoes (sem contar as linhas de chute inicial),
    raiz, fx, erro, avaliacoes_f, avaliacoes_df, convergiu e motivo.
    """
    ultima = historico[-1]
    return {
        "iteracoes": sum(1 for reg in historico if not reg.get("inicial", False)),
        "raiz": ultima["x"],
        "fx": ultima["fx"],
        "erro": ultima["erro"],
        "avaliacoes_f": ultima["avaliacoes_f"],
        "avaliacoes_df": ultima["avaliacoes_df"],
        "convergiu": ultima.get("convergiu", False),
        "motivo": ultima.get("motivo", "indefinido"),
    }


def _avaliar(g, x):
    """Avalia g(x) protegendo contra overflow (x**3 com x enorme levanta
    OverflowError em Python) e contra inf/nan vindos da própria função."""
    try:
        y = g(x)
    except (OverflowError, ZeroDivisionError):
        return None
    y = float(y)
    if not math.isfinite(y):
        return None
    return y


# --------------------------------------------------------------------------
# 1) Bissecção
# --------------------------------------------------------------------------
def bisseccao(f, a, b, eps=1e-8, max_iter=200):
    """Retorna (raiz, historico).

    Método da bissecção (slide 6). Exige f(a)*f(b) < 0; caso contrário
    levanta ValueError, pois sem troca de sinal o teorema de Bolzano não
    garante nada. O teste é feito por comparação de sinais e não pelo produto,
    para não sofrer underflow quando f(a) e f(b) são muito pequenos.

    Parâmetros
    ----------
    f        : função contínua de uma variável
    a, b     : extremos do intervalo de isolamento (ordem irrelevante)
    eps      : tolerância do critério combinado
    max_iter : número máximo de iterações (rede de segurança)
    """
    if eps <= 0:
        raise ValueError("eps deve ser positivo (recebido: %r)" % eps)
    if max_iter < 1:
        raise ValueError("max_iter deve ser >= 1 (recebido: %r)" % max_iter)

    a, b = float(a), float(b)
    if a > b:                      # aceita o intervalo em qualquer ordem
        a, b = b, a
    if a == b:
        raise ValueError("intervalo degenerado: a == b == %g" % a)

    f_cont = contador(f)
    fa, fb = f_cont(a), f_cont(b)

    # Validação de entrada: equivale a f(a)*f(b) >= 0, sem risco de underflow.
    if fa == 0.0 or fb == 0.0 or (fa > 0.0) == (fb > 0.0):
        raise ValueError(
            "f(a)*f(b) >= 0: nao ha troca de sinal em [%g, %g] "
            "(f(a) = %.6g, f(b) = %.6g). Faca a Fase I (isolamento) antes."
            % (a, b, fa, fb))

    historico = []
    x = 0.5 * (a + b)
    convergiu = False
    motivo = "max_iter = %d atingido SEM convergencia" % max_iter

    for k in range(1, max_iter + 1):
        erro = 0.5 * (b - a)       # = (b0 - a0)/2^k = cota para |x_k - xi|
        x = a + 0.5 * (b - a)      # ponto médio (forma numericamente estável)
        fx = f_cont(x)
        historico.append(_linha(k, x, fx, erro, f_cont.n, 0, a=a, b=b))

        if fx == 0.0:
            convergiu, motivo = True, "f(x) = 0 exatamente"
            break
        if erro < eps or abs(fx) < eps:
            convergiu, motivo = True, _motivo(erro, fx, eps)
            break

        if (fa > 0.0) != (fx > 0.0):   # troca de sinal em [a, x]
            b, fb = x, fx
        else:                          # troca de sinal em [x, b]
            a, fa = x, fx

    _finalizar(historico, convergiu, motivo)
    return x, historico


# --------------------------------------------------------------------------
# 2) Newton-Raphson
# --------------------------------------------------------------------------
def newton(f, df, x0, eps=1e-8, max_iter=200):
    """Retorna (raiz, historico).

    Método de Newton-Raphson (slide 9): x_{k+1} = x_k - f(x_k)/f'(x_k).

    Tratamento de f'(x_k) = 0: o método NÃO divide por zero. Ele para,
    devolve o melhor x obtido até ali e registra convergiu = False com
    motivo = "derivada nula ...". A mesma política vale para passos que
    estouram a faixa dos floats (divergência para +-infinito).
    """
    if eps <= 0:
        raise ValueError("eps deve ser positivo (recebido: %r)" % eps)
    if max_iter < 1:
        raise ValueError("max_iter deve ser >= 1 (recebido: %r)" % max_iter)

    f_cont, df_cont = contador(f), contador(df)
    x = float(x0)
    fx = f_cont(x)
    historico = [_linha(1, x, fx, math.inf, f_cont.n, df_cont.n, inicial=True)]

    if abs(fx) < eps:              # o chute inicial já é raiz
        _finalizar(historico, True, "|f(x0)| < eps (eps = %g)" % eps)
        return x, historico

    convergiu = False
    motivo = "max_iter = %d atingido SEM convergencia" % max_iter

    for i in range(1, max_iter + 1):
        dfx = df_cont(x)

        if dfx == 0.0 or not math.isfinite(dfx):
            motivo = ("derivada nula em x = %.12g: a tangente e horizontal e "
                      "Newton nao tem para onde ir" % x)
            break

        x_novo = x - fx / dfx
        if not math.isfinite(x_novo):
            motivo = "passo nao finito em x = %.12g (divergencia)" % x
            break

        f_novo = _avaliar(f_cont, x_novo)
        if f_novo is None:
            motivo = ("nao foi possivel avaliar f em x = %.12g (overflow ou "
                      "ponto fora do dominio de f)" % x_novo)
            break

        erro = abs(x_novo - x)
        historico.append(_linha(i + 1, x_novo, f_novo, erro,
                                f_cont.n, df_cont.n))
        x, fx = x_novo, f_novo

        if erro < eps or abs(fx) < eps:
            convergiu, motivo = True, _motivo(erro, fx, eps)
            break

    _finalizar(historico, convergiu, motivo)
    return x, historico


# --------------------------------------------------------------------------
# 3) Secante
# --------------------------------------------------------------------------
def secante(f, x0, x1, eps=1e-8, max_iter=200):
    """Retorna (raiz, historico).

    Método da secante (slide 12): troca a derivada de Newton pela inclinação
    da reta que passa por (x_{k-1}, f(x_{k-1})) e (x_k, f(x_k)).

    Tratamento do denominador nulo: se f(x_k) == f(x_{k-1}) o método para,
    devolve o melhor x obtido e registra convergiu = False -- é o
    cancelamento catastrófico avisado no slide 13.
    """
    if eps <= 0:
        raise ValueError("eps deve ser positivo (recebido: %r)" % eps)
    if max_iter < 1:
        raise ValueError("max_iter deve ser >= 1 (recebido: %r)" % max_iter)
    if float(x0) == float(x1):
        raise ValueError("x0 e x1 devem ser distintos (ambos = %g)" % float(x0))

    f_cont = contador(f)
    x_ant, x = float(x0), float(x1)
    f_ant = f_cont(x_ant)
    fx = f_cont(x)
    historico = [
        _linha(1, x_ant, f_ant, math.inf, 1, 0, inicial=True),
        _linha(2, x, fx, math.inf, 2, 0, inicial=True),
    ]

    if abs(fx) < eps:              # x1 já é raiz
        _finalizar(historico, True, "|f(x1)| < eps (eps = %g)" % eps)
        return x, historico

    convergiu = False
    motivo = "max_iter = %d atingido SEM convergencia" % max_iter

    for i in range(1, max_iter + 1):
        denominador = fx - f_ant

        if denominador == 0.0 or not math.isfinite(denominador):
            motivo = ("denominador nulo: f(x_k) = f(x_k-1) = %.6g "
                      "(cancelamento catastrofico)" % fx)
            break

        x_novo = x - fx * (x - x_ant) / denominador
        if not math.isfinite(x_novo):
            motivo = "passo nao finito em x = %.12g (divergencia)" % x
            break

        f_novo = _avaliar(f_cont, x_novo)
        if f_novo is None:
            motivo = ("nao foi possivel avaliar f em x = %.12g (overflow ou "
                      "ponto fora do dominio de f)" % x_novo)
            break

        erro = abs(x_novo - x)
        historico.append(_linha(i + 2, x_novo, f_novo, erro, f_cont.n, 0))
        x_ant, f_ant = x, fx
        x, fx = x_novo, f_novo

        if erro < eps or abs(fx) < eps:
            convergiu, motivo = True, _motivo(erro, fx, eps)
            break

    _finalizar(historico, convergiu, motivo)
    return x, historico
