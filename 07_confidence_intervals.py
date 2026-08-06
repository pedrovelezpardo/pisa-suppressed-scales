#!/usr/bin/env python3
"""Feldt (1965) confidence intervals for the counterfactual alphas.

Under within-construct matrix sampling a given pair of items is jointly administered to
C(8,3)/C(10,5) = 22.2% of a group, so the effective sample size per covariance, not the
group size, is used.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import numpy as np, pandas as pd
from scipy.stats import f as Fdist
from math import comb
G=pd.read_csv(str(cfg.DERIVED / "alfa_por_grupo_lengua.csv"))
Q=pd.read_csv(str(cfg.DERIVED / "contrafactico_final.csv"))
K=5                                    # longitud del formulario contrafáctico
P_PAR = comb(8,3)/comb(10,5)           # prob. de que un par concreto sea administrado junto
print(f"proporción de la muestra que responde un par dado de ítems: {P_PAR:.3f}")

def feldt(a, n, k=K, conf=0.95):
    if not np.isfinite(a) or n<10: return np.nan, np.nan
    q=(1-conf)/2; gl1=n-1; gl2=(n-1)*(k-1)
    L=1-(1-a)*Fdist.ppf(1-q, gl1, gl2)
    U=1-(1-a)*Fdist.ppf(q,   gl1, gl2)
    return L,U

b=G.groupby("constructo").apply(lambda g:(g.alfa_forma_sb-g.alfa_oecd).median(), include_groups=False)
G["b"]=G.constructo.map(b)
G["n_ef"]=(G.n*P_PAR).round().astype(int)
for col,new in (("dir5","d"),("inv5","i")):
    lu=[feldt(a-bb, ne) for a,bb,ne in zip(G[col],G.b,G.n_ef)]
    G[new+"_lo"]=[x[0] for x in lu]; G[new+"_hi"]=[x[1] for x in lu]
    G[new+"_c"]=G[col]-G.b

sup=set(zip(Q.constructo,Q.CNT))
S=G[[ (k,c) in sup for k,c in zip(G.constructo,G.CNT)]]
per=S.groupby(["constructo","CNT"]).agg(
    ng=("lengua","size"), n_min=("n","min"),
    d_c=("d_c","min"), d_lo=("d_lo","min"), i_c=("i_c","min"), i_lo=("i_lo","min")).reset_index()
print(f"\nceldas suprimidas: {len(per)}")
print("="*96)
print("EL CONTRAFÁCTICO CON INFERENCIA (Feldt, 95 %, n efectivo por muestreo matricial)")
print("="*96)
print(f"  {'punto (corregido) >= 0,60':52} directa {int((per.d_c>=.60).sum()):>3}/158   "
      f"invertida {int((per.i_c>=.60).sum()):>3}/158   alguna {int(((per.d_c>=.60)|(per.i_c>=.60)).sum()):>3}/158")
print(f"  {'LÍMITE INFERIOR del IC 95 % >= 0,60 en todos los grupos':52} directa {int((per.d_lo>=.60).sum()):>3}/158   "
      f"invertida {int((per.i_lo>=.60).sum()):>3}/158   alguna {int(((per.d_lo>=.60)|(per.i_lo>=.60)).sum()):>3}/158")
print(f"\n  amplitud mediana del IC (mitad directa): {(S.d_hi-S.d_lo).median():.4f}")
print(f"  n efectivo mediano por par de ítems: {int(S.n_ef.median()):,}")
print("\n  las celdas cuyo límite inferior NO llega a 0,60 con la mitad directa:")
print("  "+per[per.d_lo<0.60][["constructo","CNT","ng","n_min","d_c","d_lo","i_c","i_lo"]]
      .round(3).sort_values("d_lo").to_string(index=False).replace("\n","\n  "))
per.to_csv("contrafactico_con_IC.csv",index=False)
G.to_csv(str(cfg.DERIVED / "alfa_por_grupo_lengua.csv"),index=False)
