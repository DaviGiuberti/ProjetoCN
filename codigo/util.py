"""Coisas de saída: gravar o que o script imprime, pasta de figuras e
números com vírgula para colar no relatório."""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.ticker import FuncFormatter          # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
PASTA_FIG = RAIZ / "figuras"
PASTA_FIG.mkdir(exist_ok=True)

VIRGULA = FuncFormatter(lambda v, pos: f"{v:g}".replace(".", ","))

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.formatter.use_locale": False})


class _Tee:
    def __init__(self, caminho):
        self.arquivo = open(caminho, "w", encoding="utf-8")
        self.terminal = sys.stdout

    def write(self, texto):
        self.terminal.write(texto)
        self.arquivo.write(texto)

    def flush(self):
        self.terminal.flush()
        self.arquivo.flush()


def grava_saida(nome):
    """Tudo o que for impresso daqui em diante vai também para RAIZ/nome."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout = _Tee(RAIZ / nome)


def titulo(texto):
    print("\n" + "=" * 78)
    print(texto)
    print("=" * 78)


def br(x, casas=4):
    """Número com vírgula decimal: br(0.5) -> '0,5000'."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "{}"
    s = "%.*f" % (casas, x)
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace(".", ",")


def cien(x, casas=1):
    """Notação científica para o LaTeX: cien(1.2e-5) -> '1,2 \\times 10^{-5}'."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "{}"
    if x == 0:
        return "0"
    if math.isinf(x):
        return "\\infty"
    m, e = ("%.*e" % (casas, x)).split("e")
    return "%s \\times 10^{%d}" % (m.replace(".", ","), int(e))


def salva(fig, nome):
    fig.savefig(PASTA_FIG / nome, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  figura salva: figuras/%s" % nome)
