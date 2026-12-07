# Projeto final de Cálculo Numérico (UNIFESP/ICT, 2026)

Análise Numérica da Cinemática Inversa, Condicionamento e Singularidades em
Robótica Manipuladora, estudada num manipulador planar 3R. O relatório está em
`relatorio_final.tex` (e no PDF gerado a partir dele).

## Estrutura

```
codigo/
  robo.py         cinemática direta, F, Jacobiana, solução analítica, kappa2
  metodos.py      rotinas numéricas (LU, QR, Newton e variantes, passo
                  amortecido, Jacobiana transposta, Euler, RK4, Simpson,
                  interpolação); cada função diz de qual aula ou TC veio
  zeros_tc1.py    bissecção, Newton e secante do TC1, sem mudanças
  util.py         gravação das saídas e números com vírgula decimal
  validacao.py    validação contra a solução analítica
  eixo_a.py       Newton, LU e pivotamento, ordem, Jacobiana discreta e congelada
  eixo_b.py       condicionamento, unidades, LU x QR, passo amortecido, J transposta
  eixo_c.py       trajetórias: Newton ponto a ponto, EDO, alcance crítico,
                  Simpson, encoders, fenômeno de Runge
  eixo_d.py       calibração dos elos por mínimos quadrados
figuras/          figuras geradas pelos scripts
saida_*.txt       saída completa de cada script (no fim, as linhas das tabelas)
referencias.bib   referências do relatório
```

## Como rodar

Na pasta do projeto:

```
pip install -r requirements.txt
python codigo/validacao.py
python codigo/eixo_a.py
python codigo/eixo_b.py
python codigo/eixo_c.py
python codigo/eixo_d.py
```

Os scripts são independentes. As sementes dos sorteios estão fixas, então
cada rodada reproduz os mesmos números (só as linhas de tempo mudam). Na nossa
máquina o `eixo_b.py` levou cerca de 2 min e 30 s; os outros, de 2 a 30 s. Nenhuma rotina pronta de resolução de
sistemas não lineares é usada; do `numpy.linalg` usamos só a `svd` (para
calcular kappa2) e a `solve` (como comparação independente no experimento B3).

## Relatório

```
pdflatex relatorio_final
bibtex relatorio_final
pdflatex relatorio_final
pdflatex relatorio_final
```

Repositório: <https://github.com/DaviGiuberti/ProjetoCN>
