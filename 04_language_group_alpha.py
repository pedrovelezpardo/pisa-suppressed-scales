#!/usr/bin/env python3
"""Cronbach's alpha per country-by-language group, for the seven constructs, using the OECD's
own grouping rule: a language group is treated separately when its sample size exceeds 150
and the sum of its weights exceeds 300.

For every group it computes the alpha of the administered form, the alpha of the full
ten-item scale, and the alpha of a hypothetical single-valence form of each valence.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import sys, re, time; import numpy as np, pandas as pd, pyreadstat, openpyxl
from pisa_sses import irt as PP
from pisa_sses.pipeline import NOM, leer_tabla, CONSTRUCTOS

wb=openpyxl.load_workbook(str(cfg.OECD_TABLES),
                          read_only=True, data_only=True)
def valencias(cl):
    t=leer_tabla(wb,cl); t=t[t.iloc[:,0].astype(str).str.strip()=="International"]
    it,rv,vis=[],[],set()
    for _,r in t.iterrows():
        i=r["Item"]
        if isinstance(i,str) and i.startswith("ST") and i not in vis:
            vis.add(i); it.append(i); rv.append(str(r["Reversed"]).strip().upper()=="R")
    return it, np.array(rv)

CFG={k:dict(items=valencias(v["t_items"])[0], inv=valencias(v["t_items"])[1], etq=v["etq"])
     for k,v in CONSTRUCTOS.items()}
todos=sorted({i for c in CFG.values() for i in c["items"]})
_,meta=pyreadstat.read_sav(str(cfg.SAV), metadataonly=True)
LAB={int(k):v for k,v in meta.variable_value_labels["LANGTEST_QQQ"].items()}
df,_=pyreadstat.read_sav(str(cfg.SAV),
        usecols=["CNT","SENWT","LANGTEST_QQQ"]+list(CONSTRUCTOS)+todos)
print(f"{len(df):,} filas leídas", flush=True)

def sb(a,k,k0=5):
    if not np.isfinite(a): return np.nan
    n=k0/k; return n*a/(1+(n-1)*a)

filas=[]
for k,c in CFG.items():
    t0=time.time(); items,inv=c["items"],c["inv"]
    d=df[["CNT","SENWT","LANGTEST_QQQ",k]+items].copy()
    crudo=d[items].where(d[items].isin([1,2,3,4,5]))
    for j,it in enumerate(items):
        v=d[it].where(d[it].between(1,5)); d[it]=(5-v) if inv[j] else (v-1)
    vale=d[items].notna().sum(axis=1)>=3
    d, crudo = d[vale].reset_index(drop=True), crudo[vale].reset_index(drop=True)
    sl=PP.straightliners(crudo, items, inv)
    d=d[~sl.to_numpy()].reset_index(drop=True)
    # criterio de la OCDE para separar un grupo de lengua, sobre la muestra analítica
    g=d.groupby(["CNT","LANGTEST_QQQ"]).agg(n=("SENWT","size"), w=("SENWT","sum")).reset_index()
    g=g[(g.n>150)&(g.w>300)]
    i_dir=[q for q in range(len(items)) if not inv[q]]
    i_inv=[q for q in range(len(items)) if inv[q]]
    fuera=len(d)-int(g.n.sum())
    for _,r in g.iterrows():
        s=d[(d.CNT==r.CNT)&(d.LANGTEST_QQQ==r.LANGTEST_QQQ)]
        X=s[items].to_numpy(float); w=s.SENWT.to_numpy()
        af=PP.alfa_por_formulario(X)
        a10=PP.alfa_pares(X,w); ad=PP.alfa_pares(X[:,i_dir],w); ai=PP.alfa_pares(X[:,i_inv],w)
        filas.append(dict(constructo=k, etiqueta=c["etq"], CNT=r.CNT,
            lengua=int(r.LANGTEST_QQQ), lengua_nombre=LAB.get(int(r.LANGTEST_QQQ),"?"),
            n=int(r.n), suma_pesos=float(r.w), n_invertidos=int(inv.sum()),
            alfa_forma=af, alfa_forma_sb=sb(a10,len(items)),
            alfa_par_todos=a10, alfa_par_directos=ad, alfa_par_invertidos=ai,
            dir5=sb(ad,len(i_dir)), inv5=sb(ai,len(i_inv)),
            con_indice=bool(s[k].notna().mean()>0.01)))
    pd.DataFrame(filas).to_csv(str(cfg.DERIVED / str(cfg.DERIVED / "alfa_por_grupo_lengua.csv")),index=False)
    print(f"  {c['etq']:22} {len(g):>3} grupos, {fuera:,} estudiantes fuera de grupo "
          f"[{time.time()-t0:.0f}s]", flush=True)
print("LISTO")
