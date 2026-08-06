#!/usr/bin/env python3
"""Summarise the external-criterion analysis: reliability of each half, disattenuated
correlations, their between-country dispersion, and whether they are moderated by the
country's official rate of extreme invariant responding.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
pd.set_option("display.width",215)
D=pd.read_csv(str(cfg.DERIVED / "criterio_externo.csv"))
P=pd.read_csv(str(cfg.DERIVED / str(cfg.DERIVED / "sel7_por_pais.csv")))[["constructo","CNT","sl_oecd","con_indice"]]
R=pd.read_csv(str(cfg.DERIVED / str(cfg.DERIVED / "sel7_contexto_pais.csv"))).set_index("CNT")
D=D.merge(P,on=["constructo","CNT"],how="left").join(R,on="CNT")
CR=["MATH","READ","ESCS","REPEAT","SKIPPING","EXPECEDU"]
print(f"{len(D)} filas país×constructo, {D.constructo.nunique()} constructos\n")

print("="*112); print("1) FIABILIDAD DE CADA MITAD (marginal, del modelo)"); print("="*112)
f=D.groupby("etiqueta")[["fiab_directa","fiab_invertida"]].median()
print(f.round(3).to_string())

print()
print("="*112); print("2) CORRELACIÓN DESATENUADA CON CADA CRITERIO — mediana entre países"); print("="*112)
rows=[]
for k,g in D.groupby("etiqueta"):
    r={"constructo":k}
    for cr in CR:
        r[cr+"_dir"]=g[f"rc_directa_{cr}"].median(); r[cr+"_inv"]=g[f"rc_invertida_{cr}"].median()
    rows.append(r)
T=pd.DataFrame(rows).set_index("constructo")
print(T[[c for cr in CR for c in (cr+"_dir",cr+"_inv")]].round(3).to_string())

print()
print("="*112); print("3) ESTABILIDAD ENTRE PAÍSES (DE de la correlación desatenuada). Menos es mejor."); print("="*112)
rows=[]
for k,g in D.groupby("etiqueta"):
    r={"constructo":k}
    for cr in CR:
        r[cr+"_dir"]=g[f"rc_directa_{cr}"].std(); r[cr+"_inv"]=g[f"rc_invertida_{cr}"].std()
    rows.append(r)
E=pd.DataFrame(rows).set_index("constructo")
print(E[[c for cr in CR for c in (cr+"_dir",cr+"_inv")]].round(3).to_string())
print("\n  media global de la DE:  directa %.4f   invertida %.4f"
      % (np.nanmean([E[cr+"_dir"] for cr in CR]), np.nanmean([E[cr+"_inv"] for cr in CR])))

print()
print("="*112); print("4) LA PRUEBA DECISIVA — ¿la relación con el criterio se degrada donde hay más"); print("   respuesta invariante extrema? Correlación entre la tasa oficial y la r de cada mitad."); print("="*112)
for cr in ["MATH","READ","ESCS"]:
    print(f"\n  criterio: {cr}")
    for k,g in D.groupby("etiqueta"):
        g=g.dropna(subset=["sl_oecd"])
        a=spearmanr(g.sl_oecd,g[f"rc_directa_{cr}"],nan_policy="omit").statistic
        b=spearmanr(g.sl_oecd,g[f"rc_invertida_{cr}"],nan_policy="omit").statistic
        print(f"    {k:22} directa {a:+.3f}   invertida {b:+.3f}   diferencia {b-a:+.3f}")

print()
print("="*112); print("5) EN LOS PAÍSES SUPRIMIDOS FRENTE A LOS PUBLICADOS"); print("="*112)
for cr in ["MATH","ESCS"]:
    print(f"\n  criterio: {cr}   (mediana de la r desatenuada)")
    for k,g in D.groupby("etiqueta"):
        s=g[g.con_indice==False]; p=g[g.con_indice==True]
        if len(s)<5 or len(p)<5: continue
        print(f"    {k:22} directa: pub {p[f'rc_directa_{cr}'].median():+.3f} sup {s[f'rc_directa_{cr}'].median():+.3f} "
              f"(dif {s[f'rc_directa_{cr}'].median()-p[f'rc_directa_{cr}'].median():+.3f})   |   "
              f"invertida: pub {p[f'rc_invertida_{cr}'].median():+.3f} sup {s[f'rc_invertida_{cr}'].median():+.3f} "
              f"(dif {s[f'rc_invertida_{cr}'].median()-p[f'rc_invertida_{cr}'].median():+.3f})")
