#!/usr/bin/env python3
"""Simulation of the mechanism, with no careless respondents.

Ten five-category items, a general factor loading 1 on every item, an orthogonal method
factor on the k reverse-worded items, and matrix sampling of 5 of 10. Panel A varies the
general-factor loading of the reverse-worded items; panel B varies k.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import sys; import numpy as np, pandas as pd
from pisa_sses import irt as PP
from math import comb
rng=np.random.default_rng(20260803)
N, J, NCAT = 8000, 10, 5
C = np.tile(np.linspace(1.6,-1.6,NCAT-1), (J,1))   # intersecciones iguales para todos

def simula(gam, k_inv, n=N, lam=1.0):
    """gam = carga en el factor GENERAL de los ítems invertidos (los directos la tienen en 1).
    lam = carga en el factor de método de los invertidos. En los datos reales lo que se
    observa no es que se añada método, sino que la carga general de los invertidos SE CAE."""
    inv=np.zeros(J,bool); inv[:k_inv]=True
    ag=np.where(inv, gam, 1.0); am=np.where(inv, lam, 0.0)
    tg=rng.standard_normal(n); tm=rng.standard_normal(n)
    X=np.empty((n,J))
    for j in range(J):
        u=ag[j]*tg+am[j]*tm
        z=np.zeros((n,NCAT)); acc=np.zeros(n)
        for kk in range(1,NCAT):
            acc=acc+u+C[j,kk-1]; z[:,kk]=acc
        z-=z.max(1,keepdims=True); e=np.exp(z); p=e/e.sum(1,keepdims=True)
        X[:,j]=(p.cumsum(1) < rng.random(n)[:,None]).sum(1)
    # muestreo matricial: 5 de 10 por estudiante
    Xm=np.full((n,J), np.nan)
    for i in range(n):
        s=rng.choice(J,5,replace=False); Xm[i,s]=X[i,s]
    a_forma = PP.alfa_por_formulario(Xm, min_items=3, min_n=15)
    i_dir=np.where(~inv)[0]; i_inv=np.where(inv)[0]
    def a_completo(M):
        kk=M.shape[1]
        if kk<2: return np.nan
        S=np.cov(M,rowvar=False,ddof=1)
        return kk/(kk-1)*(1-np.trace(S)/S.sum())
    # alfa de un formulario de 5 ítems de una sola valencia, administrado entero
    a_dir = a_completo(X[:, i_dir[:5]]) if len(i_dir)>=5 else np.nan
    a_inv = a_completo(X[:, i_inv[:5]]) if len(i_inv)>=5 else np.nan
    # y proyectado a 5 si la mitad es más corta
    def sb(a,kk,k0=5):
        if not np.isfinite(a): return np.nan
        r=k0/kk; return r*a/(1+(r-1)*a)
    if len(i_dir)<5: a_dir=sb(a_completo(X[:,i_dir]), len(i_dir))
    if len(i_inv)<5: a_inv=sb(a_completo(X[:,i_inv]), len(i_inv))
    a_10 = a_completo(X)
    return a_forma, a_dir, a_inv, a_10

print("="*100)
print("A) LA CARGA GENERAL DE LOS ÍTEMS INVERTIDOS SE CAE (5 de 10 invertidos, como estrés)")
print("   Sin un solo respondiente descuidado. Sólo cambia gamma.")
print("="*100)
print(f"{'gamma':>7} {'omega_metodo':>13} {'alfa FORMULARIO':>16} {'5 directos':>12} {'5 invertidos':>13} {'los 10':>9}   veredicto")
fil=[]
for gam in [1.0,0.8,0.6,0.5,0.4,0.3,0.2,0.1,0.0]:
    af,ad,ai,a10=simula(gam,5)
    om=1.0/(1.0+gam**2)
    v = "SUPRIMIDA" if af<0.60 else ""
    if af<0.60 and ad>=.60 and ai>=.60: v+="  <- pero las DOS mitades pasan"
    print(f"{gam:>7.1f} {om:>13.3f} {af:>16.3f} {ad:>12.3f} {ai:>13.3f} {a10:>9.3f}   {v}")
    fil.append(dict(gamma_general_invertidos=gam,omega_metodo=om,k_invertidos=5,
                    alfa_formulario=af,alfa_5_directos=ad,alfa_5_invertidos=ai,alfa_10=a10))

print()
print("="*92)
print("B) NÚMERO DE ÍTEMS INVERTIDOS (gamma fijo en 0,2) — el control de curiosidad")
print("="*92)
print(f"{'k inv':>6} {'alfa FORMULARIO':>16} {'directos->5':>13} {'invertidos->5':>14}   veredicto")
for k in [2,3,4,5,6,7]:
    af,ad,ai,a10=simula(0.2,k)
    print(f"{k:>6} {af:>16.3f} {ad:>13.3f} {ai:>14.3f}   {'SUPRIMIDA' if af<0.60 else ''}")
    fil.append(dict(gamma_general_invertidos=0.2,k_invertidos=k,alfa_formulario=af,
                    alfa_5_directos=ad,alfa_5_invertidos=ai,alfa_10=a10))
pd.DataFrame(fil).to_csv(str(cfg.DERIVED / str(cfg.DERIVED / "simulacion_mecanismo.csv")),index=False)
print("\n-> simulacion_mecanismo.csv")
