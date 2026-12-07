"""Modelo do manipulador planar 3R usado em todo o projeto.

Notação da proposta: theta = (t1, t2, t3), t12 = t1 + t2, t123 = t1 + t2 + t3.
A pose do efetuador é p = (x, y, phi), com phi = t123.
Comprimentos de referência: L1 = 1,0 m, L2 = 0,8 m e L3 = 0,5 m.
"""
import math

import numpy as np

L_NOM = np.array([1.0, 0.8, 0.5])          # m
ELL = float(L_NOM.sum())                   # l = L1 + L2 + L3 = 2,3 m


def cinematica_direta(theta, L=L_NOM):
    """p(theta) = (x, y, phi)."""
    t1, t2, t3 = theta
    t12 = t1 + t2
    t123 = t12 + t3
    x = L[0] * math.cos(t1) + L[1] * math.cos(t12) + L[2] * math.cos(t123)
    y = L[0] * math.sin(t1) + L[1] * math.sin(t12) + L[2] * math.sin(t123)
    return np.array([x, y, t123])


def F(theta, pd, L=L_NOM):
    """F(theta) = p(theta) - p_d."""
    return cinematica_direta(theta, L) - np.asarray(pd, dtype=np.float64)


def jacobiana(theta, L=L_NOM):
    """Matriz Jacobiana de p (e de F) em relação a theta."""
    t1, t2, t3 = theta
    s1, c1 = math.sin(t1), math.cos(t1)
    s12, c12 = math.sin(t1 + t2), math.cos(t1 + t2)
    s123, c123 = math.sin(t1 + t2 + t3), math.cos(t1 + t2 + t3)
    return np.array([
        [-L[0] * s1 - L[1] * s12 - L[2] * s123, -L[1] * s12 - L[2] * s123, -L[2] * s123],
        [L[0] * c1 + L[1] * c12 + L[2] * c123, L[1] * c12 + L[2] * c123, L[2] * c123],
        [1.0, 1.0, 1.0],
    ])


def det_jacobiana(theta, L=L_NOM):
    """det J = L1 L2 sen(t2) (deduzido no relatório)."""
    return L[0] * L[1] * math.sin(theta[1])


def punho(pd, L=L_NOM):
    """Ponto do punho w = (x_d - L3 cos phi_d, y_d - L3 sen phi_d)."""
    return np.array([pd[0] - L[2] * math.cos(pd[2]), pd[1] - L[2] * math.sin(pd[2])])


def alcancavel(pd, L=L_NOM):
    """|L1 - L2| <= ||w||_2 <= L1 + L2. Devolve (bool, ||w||_2)."""
    r = float(np.hypot(*punho(pd, L)))
    return abs(L[0] - L[1]) <= r <= L[0] + L[1], r


def ik_analitica(pd, ramo=+1, L=L_NOM):
    """Solução fechada da proposta. ramo = +1 (t2 > 0, cotovelo acima) ou
    -1 (t2 < 0, cotovelo abaixo). Devolve None se a pose não for alcançável.
    Arredondamentos de 1e-12 em cos(t2) são aceitos (pose sobre a fronteira)."""
    w = punho(pd, L)
    r2 = float(w @ w)
    c2 = (r2 - L[0] ** 2 - L[1] ** 2) / (2 * L[0] * L[1])
    if c2 > 1 + 1e-12 or c2 < -1 - 1e-12:
        return None
    c2 = min(1.0, max(-1.0, c2))
    t2 = ramo * math.acos(c2)
    t1 = math.atan2(w[1], w[0]) - math.atan2(L[1] * math.sin(t2), L[0] + L[1] * math.cos(t2))
    t3 = pd[2] - t1 - t2
    return np.array([t1, t2, t3])


def embrulha(a):
    """Leva ângulos para (-pi, pi]."""
    a = np.asarray(a, dtype=np.float64)
    return np.pi - np.mod(np.pi - a, 2 * np.pi)


def erro_angular(theta, ref):
    """max_i |theta_i - ref_i| em radianos, descontando voltas de 2 pi
    (t1 + 2 pi e t3 - 2 pi dão a mesma pose)."""
    return float(np.max(np.abs(embrulha(np.asarray(theta) - np.asarray(ref)))))


def pontos_do_braco(theta, L=L_NOM):
    """Coordenadas da base, das juntas 2 e 3 e do efetuador (para desenhar)."""
    t1, t2, t3 = theta
    p0 = np.zeros(2)
    p1 = p0 + L[0] * np.array([math.cos(t1), math.sin(t1)])
    p2 = p1 + L[1] * np.array([math.cos(t1 + t2), math.sin(t1 + t2)])
    p3 = p2 + L[2] * np.array([math.cos(t1 + t2 + t3), math.sin(t1 + t2 + t3)])
    return np.array([p0, p1, p2, p3])


def kappa2(A):
    """kappa_2 = sigma_max / sigma_min pelos valores singulares do numpy
    (só para medir; a proposta permite numpy.linalg.svd para isso)."""
    s = np.linalg.svd(np.asarray(A, dtype=np.float64), compute_uv=False)
    return float(s[0] / s[-1]) if s[-1] > 0 else math.inf


def sigmas(A):
    return np.linalg.svd(np.asarray(A, dtype=np.float64), compute_uv=False)
