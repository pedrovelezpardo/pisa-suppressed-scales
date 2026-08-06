#!/usr/bin/env python3
"""The counterfactual, evaluated in the OECD's own unit of analysis.

For each of the 158 country-by-construct cells listed as suppressed in Table 19.A.14, tests
whether a single-valence half of the scale would have reached alpha = 0.60 in every one of
that country's language groups. Estimates are corrected for the estimator bias measured in
the previous script.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import numpy as np, pandas as pd, sys
from pisa_sses.pipeline import NOM
pd.set_option("display.width",210)
IDX=["ASSERAGR","COOPAGR","CURIOAGR","EMOCOAGR","EMPATAGR","PERSEVAGR","STRESAGR"]
ETQ=dict(zip(IDX,["Asertividad","Cooperación","Curiosidad","Control emocional","Empatía","Perseverancia","Resistencia al estrés"]))
G=pd.read_csv(str(cfg.DERIVED / "alfa_por_grupo_lengua.csv"))
S=pd.read_csv("oecd_19A14_suprimidos.csv"); S.columns=["escala","pais"]
S["escala"]=S.escala.str.strip(); S["CNT"]=S.pais.astype(str).str.strip().map(NOM)
S=S[S.escala.isin(IDX)].dropna(subset=["CNT"])
sup=set(zip(S.escala,S.CNT))
print(f"celdas suprimidas según la tabla 19.A.14: {len(sup)}")

# sesgo del estimador por pares proyectado, medido contra el alfa OFICIAL del grupo
G["sesgo_est"]=G.alfa_forma_sb-G.alfa_oecd
b=G.groupby("constructo").sesgo_est.median()
G["b"]=G.constructo.map(b)
G["dir5c"]=G.dir5-G.b; G["inv5c"]=G.inv5-G.b
G["sup"]=[ (k,c) in sup for k,c in zip(G.constructo,G.CNT) ]

Q=G[G.sup].groupby(["constructo","CNT"]).agg(
    grupos=("lengua","size"), n=("n","sum"),
    dir_min=("dir5","min"), inv_min=("inv5","min"),
    dirc_min=("dir5c","min"), invc_min=("inv5c","min"),
    alfa_ofi_min=("alfa_oecd","min")).reset_index()
print(f"celdas suprimidas con grupos ajustados por nosotros: {len(Q)} de {len(sup)}")
falt=sorted(sup-set(zip(Q.constructo,Q.CNT)))
print(f"celdas sin cobertura: {falt}")

print()
print("="*104); print("EL CONTRAFÁCTICO — todos los grupos de lengua del país deben pasar 0,60"); print("="*104)
for etq,d,i in [("sin corregir","dir_min","inv_min"),
                ("corregido por el sesgo medido (+0,017 global)","dirc_min","invc_min")]:
    print(f"  {etq:46} mitad directa {int((Q[d]>=.60).sum()):>3}/{len(Q)}   "
          f"mitad invertida {int((Q[i]>=.60).sum()):>3}/{len(Q)}   "
          f"**alguna** {int(((Q[d]>=.60)|(Q[i]>=.60)).sum()):>3}/{len(Q)}")
for extra in (0.05,0.08):
    d=Q.dirc_min-extra; i=Q.invc_min-extra
    print(f"  {'y además −'+format(extra,'.2f')+' de margen':46} mitad directa {int((d>=.60).sum()):>3}/{len(Q)}   "
          f"mitad invertida {int((i>=.60).sum()):>3}/{len(Q)}   "
          f"**alguna** {int(((d>=.60)|(i>=.60)).sum()):>3}/{len(Q)}")
print()
print("  por constructo (corregido):")
r=Q.assign(ok_d=Q.dirc_min>=.60, ok_i=Q.invc_min>=.60, ok=(Q.dirc_min>=.60)|(Q.invc_min>=.60)) \
   .groupby("constructo").agg(n=("CNT","size"), directa=("ok_d","sum"), invertida=("ok_i","sum"), alguna=("ok","sum"),
                              dir_min=("dirc_min","min"))
r["etiqueta"]=[ETQ[k] for k in r.index]
print("  "+r[["etiqueta","n","directa","invertida","alguna","dir_min"]].to_string(float_format=lambda x:f"{x:.3f}").replace("\n","\n  "))
print()
print("  las celdas que NO pasan con la mitad directa corregida:")
print("  "+Q[Q.dirc_min<0.60][["constructo","CNT","grupos","n","alfa_ofi_min","dirc_min","invc_min"]]
      .round(3).to_string(index=False).replace("\n","\n  "))
Q.to_csv(str(cfg.DERIVED / "contrafactico_final.csv"),index=False)
G.to_csv(str(cfg.DERIVED / "alfa_por_grupo_lengua.csv"),index=False)
