#!/usr/bin/env python3
"""Validate the reconstructed alpha against Table 19.A.11, group by group, and measure the
bias of the pairwise estimator.

Across 611 matched country-by-language groups the reconstruction agrees at r = 0.936 with
a median absolute difference of 0.027. The pairwise estimator projected to five items
overestimates the official group alpha by 0.017 (median); every counterfactual figure is
corrected for that bias.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import numpy as np, pandas as pd, sys, re
from pisa_sses.pipeline import NOM
pd.set_option("display.width",210)
G=pd.read_csv(str(cfg.DERIVED / "alfa_por_grupo_lengua.csv"))
IDX=["ASSERAGR","COOPAGR","CURIOAGR","EMOCOAGR","EMPATAGR","PERSEVAGR","STRESAGR"]
A=pd.read_csv("oecd_19A11_alfa.csv"); A["grupo"]=A.grupo.astype(str).str.strip()
A=A[~A.grupo.str.startswith(("Note","OECD countries","Partner","a ","b "))].copy()
A["pais"]=A.grupo.str.replace(r"\s*\(.*$","",regex=True).str.strip()
A["leng_oecd"]=A.grupo.str.extract(r"\(([^)]*)\)")[0].str.replace(r"\s*[ab]$","",regex=True)
A["CNT"]=A.pais.map(NOM)

print("="*110); print("A) VALIDACIÓN EN SU PROPIA UNIDAD: nuestro alfa_forma por grupo contra la tabla 19.A.11"); print("="*110)
# emparejar por país + la lengua nuestra contenida en la etiqueta de la OCDE
def empareja(row):
    cand=A[(A.CNT==row.CNT)]
    if len(cand)==0: return np.nan
    if len(cand)==1: return cand.index[0]
    ln=str(row.lengua_nombre).split()[0].lower().replace("å","a")
    for i,r in cand.iterrows():
        et=str(r.leng_oecd).lower().replace("å","a")
        if ln in et: return i
    return np.nan
G["ref"]=G.apply(empareja,axis=1)
G["alfa_oecd"]=[pd.to_numeric(A.loc[i,r.constructo],errors="coerce") if pd.notna(i) else np.nan
                for i,r in zip(G.ref,G.itertuples())]
print(f"  grupos nuestros: {len(G)}   emparejados con 19.A.11: {int(G.alfa_oecd.notna().sum())}")
res=[]
for k,g in G.dropna(subset=["alfa_oecd","alfa_forma"]).groupby("constructo"):
    d=g.alfa_forma-g.alfa_oecd
    res.append(dict(constructo=k, etiqueta=g.etiqueta.iloc[0], n=len(g),
        r=np.corrcoef(g.alfa_forma,g.alfa_oecd)[0,1], sesgo=d.mean(),
        dif_abs_mediana=d.abs().median(), dif_abs_max=d.abs().max()))
R=pd.DataFrame(res); print(R.to_string(index=False,float_format=lambda x:f"{x:.4f}"))
print(f"\n  GLOBAL: r={np.corrcoef(G.dropna(subset=['alfa_oecd','alfa_forma']).alfa_forma, G.dropna(subset=['alfa_oecd','alfa_forma']).alfa_oecd)[0,1]:.4f}  "
      f"sesgo {(G.alfa_forma-G.alfa_oecd).mean():+.4f}  |dif| mediana {(G.alfa_forma-G.alfa_oecd).abs().median():.4f}")

print()
print("="*110); print("B) EL SESGO DEL ESTIMADOR POR PARES, MEDIDO EN LA UNIDAD CORRECTA"); print("="*110)
G["sesgo_est"]=G.alfa_forma_sb-G.alfa_oecd     # nuestro estimador proyectado vs. el alfa OFICIAL
b=G.groupby("constructo").sesgo_est.median()
print("  sesgo mediano de (alfa por pares proyectado a 5) frente al alfa oficial del grupo:")
print("  " + b.round(4).to_string().replace("\n","\n  "))
print(f"  global: {G.sesgo_est.median():+.4f}   percentil 90: {G.sesgo_est.quantile(.9):+.4f}")

print()
print("="*110); print("C) EL CONTRAFÁCTICO EN LA UNIDAD DE LA OCDE"); print("="*110)
G["b"]=G.constructo.map(b)
G["dir5c"]=G.dir5-G.b; G["inv5c"]=G.inv5-G.b
# país suprimido = algún grupo con alfa oficial < 0,60  (su regla exacta)
G["grupo_bajo"]=G.alfa_oecd<0.60
sup=G.groupby(["constructo","CNT"]).grupo_bajo.max()
G["pais_suprimido"]=G.set_index(["constructo","CNT"]).index.map(sup)
S=G[G.pais_suprimido==True]
print(f"  grupos que pertenecen a un país suprimido: {len(S)}  en {S.groupby(['constructo','CNT']).ngroups} celdas país×constructo")
for etq,col_d,col_i in [("sin corregir","dir5","inv5"),("corregido por el sesgo","dir5c","inv5c")]:
    per=S.groupby(["constructo","CNT"]).agg(dmin=(col_d,"min"), imin=(col_i,"min"), ng=("CNT","size"))
    print(f"  {etq:24} TODOS los grupos >=0,60 en la mitad directa: {int((per.dmin>=.60).sum())}/{len(per)}   "
          f"invertida: {int((per.imin>=.60).sum())}/{len(per)}   alguna: {int(((per.dmin>=.60)|(per.imin>=.60)).sum())}/{len(per)}")
per=S.groupby(["constructo","CNT"]).agg(dmin=("dir5c","min"), imin=("inv5c","min"), ng=("CNT","size")).reset_index()
print("\n  los diez casos más ajustados (mitad directa corregida, mínimo entre grupos):")
print(per.sort_values("dmin").head(10).round(3).to_string(index=False))
G.to_csv(str(cfg.DERIVED / "alfa_por_grupo_lengua.csv"),index=False)
per.to_csv(str(cfg.DERIVED / "contrafactico_por_grupo.csv"),index=False)
