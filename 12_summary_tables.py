#!/usr/bin/env python3
"""Consolidated per-construct summary: associations with the official straightlining rate,
raw and net of country mean reading, discrimination against suppression, and the
half-scale counts.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, pearsonr
pd.set_option("display.width",220)
P=pd.read_csv(str(cfg.DERIVED / str(cfg.DERIVED / "sel7_por_pais.csv"))); C=pd.read_csv(str(cfg.DERIVED / str(cfg.DERIVED / "sel7_por_constructo.csv")))
R=pd.read_csv(str(cfg.DERIVED / str(cfg.DERIVED / "sel7_contexto_pais.csv"))).set_index("CNT")
E=dict(zip(C.constructo,C.etiqueta)); NI=dict(zip(C.constructo,C.n_invertidos))
ORD=["CURIOAGR","EMOCOAGR","PERSEVAGR","EMPATAGR","ASSERAGR","STRESAGR","COOPAGR"]
def sb(a,k): n=5/k; return n*a/(1+(n-1)*a)
def rk(x): return pd.Series(np.asarray(x,dtype=float)).rank().to_numpy()
def par(y,x,z):
    import numpy.linalg as la
    A=np.c_[np.ones(len(y)),rk(z)]
    e1=rk(y)-A@la.lstsq(A,rk(y),rcond=None)[0]; e2=rk(x)-A@la.lstsq(A,rk(x),rcond=None)[0]
    return pearsonr(e1,e2)
P["media_mit"]=(P.alfa_par_directos+P.alfa_par_invertidos)/2
P["brecha"]=P.media_mit-P.alfa_forma
fil=[]
for k in ORD:
    g=P[P.constructo==k].set_index("CNT").join(R).copy()
    ki=NI[k]; g["dir5"]=sb(g.alfa_par_directos,10-ki); g["inv5"]=sb(g.alfa_par_invertidos,ki)
    om = g.omega_alterno if k=="EMOCOAGR" else g.omega
    gg=g.dropna(subset=["sl_oecd","lectura"]); omg=(gg.omega_alterno if k=="EMOCOAGR" else gg.omega)
    gb=g.dropna(subset=["brecha","sl_oecd","lectura"])
    s=g[~g.con_indice]; p=g[g.con_indice]
    som=(s.omega_alterno if k=="EMOCOAGR" else s.omega); pom=(p.omega_alterno if k=="EMOCOAGR" else p.omega)
    fil.append(dict(constructo=k, etiqueta=E[k], n_invertidos=ki, paises=len(g),
        convergidos=int(g.convergio.sum()), suprimidos=int((~g.con_indice).sum()),
        omega_sp=spearmanr(omg,gg.sl_oecd).statistic,
        omega_sp_parcial=par(omg,gg.sl_oecd,gg.lectura).statistic,
        omega_sp_con_sl=spearmanr(gg.omega_con_sl,gg.sl_oecd).statistic,
        auc_omega=mannwhitneyu(som,pom).statistic/(len(s)*len(p)),
        brecha_sup=s.brecha.median(), brecha_pub=p.brecha.median(),
        brecha_sp=spearmanr(gb.brecha,gb.sl_oecd).statistic,
        brecha_sp_parcial=par(gb.brecha,gb.sl_oecd,gb.lectura).statistic,
        brecha_p_parcial=par(gb.brecha,gb.sl_oecd,gb.lectura).pvalue,
        auc_brecha=mannwhitneyu(s.brecha.dropna(),p.brecha.dropna()).statistic/(s.brecha.notna().sum()*p.brecha.notna().sum()),
        dir5_ge60=int((s.dir5>=0.60).sum()), inv5_ge60=int((s.inv5>=0.60).sum()),
        alguna_ge60=int(((s.dir5>=0.60)|(s.inv5>=0.60)).sum()),
        alfa10_ge60=int((s.alfa_par_todos>=0.60).sum()),
        parametrizacion=("alterna (método sobre los 3 directos)" if k=="EMOCOAGR" else "estándar")))
T=pd.DataFrame(fil)
T.to_csv(str(cfg.DERIVED / "resumen_final_sel7.csv"),index=False)
print("="*118); print("RESUMEN CONSOLIDADO"); print("="*118)
print(T[["etiqueta","n_invertidos","paises","convergidos","suprimidos","omega_sp","omega_sp_parcial",
         "auc_omega","brecha_sup","brecha_pub","brecha_sp","brecha_sp_parcial","auc_brecha",
         "dir5_ge60","inv5_ge60","alguna_ge60","alfa10_ge60"]].to_string(index=False,float_format=lambda x:f"{x:.3f}"))
print()
print(f"  omega: Spearman positivo en {int((T.omega_sp>0).sum())}/7, mediana {T.omega_sp.median():+.3f}; "
      f"parcial > 0 con p<0.05 en {int((T.omega_sp_parcial>0).sum())}/7")
print(f"  brecha: Spearman positivo en {int((T.brecha_sp>0).sum())}/7, mediana {T.brecha_sp.median():+.3f}; "
      f"parcial p<0.05 en {int((T.brecha_p_parcial<0.05).sum())}/7  ({', '.join(T.etiqueta[T.brecha_p_parcial<0.05])})")
print(f"  AUC de la brecha contra la supresión: mediana {T.auc_brecha.median():.3f}")
print(f"  TOTAL suprimidos {int(T.suprimidos.sum())}: mitad directa >=0,60 en {int(T.dir5_ge60.sum())}, "
      f"invertida en {int(T.inv5_ge60.sum())}, al menos una en {int(T.alguna_ge60.sum())}, escala de 10 en {int(T.alfa10_ge60.sum())}")
# resultado 2 con la parametrización correcta
d2=C.set_index("constructo").loc[ORD]
om2=[T.set_index("constructo").loc[k,"omega_sp"] for k in ORD]
print(f"\n  RESULTADO 2 (omega_global vs % sin índice): Spearman "
      f"{spearmanr(d2.omega_global,d2.pct_sin).statistic:+.3f} (p={spearmanr(d2.omega_global,d2.pct_sin).pvalue:.3f})")
print(f"  con n_invertidos como predictor: {spearmanr(d2.n_invertidos,d2.pct_sin).statistic:+.3f} "
      f"(p={spearmanr(d2.n_invertidos,d2.pct_sin).pvalue:.3f})")
