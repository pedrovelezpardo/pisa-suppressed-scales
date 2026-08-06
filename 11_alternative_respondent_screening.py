#!/usr/bin/env python3
"""The alternative to a shorter scale: screening out inconsistent respondents.

Applies the mean absolute difference index between the two valences at four thresholds and
recomputes the administered-form alpha per group, requiring as the OECD does that every
language group of a country clear 0.60.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import sys, time; import numpy as np, pandas as pd, pyreadstat, openpyxl
from pisa_sses import irt as PP
from pisa_sses.pipeline import leer_tabla, CONSTRUCTOS
wb=openpyxl.load_workbook(str(cfg.OECD_TABLES),read_only=True,data_only=True)
def val(cl):
    t=leer_tabla(wb,cl); t=t[t.iloc[:,0].astype(str).str.strip()=="International"]
    it,rv,vis=[],[],set()
    for _,r in t.iterrows():
        i=r["Item"]
        if isinstance(i,str) and i.startswith("ST") and i not in vis:
            vis.add(i); it.append(i); rv.append(str(r["Reversed"]).strip().upper()=="R")
    return it,np.array(rv)
CFG={k:dict(items=val(v["t_items"])[0], inv=val(v["t_items"])[1], etq=v["etq"]) for k,v in CONSTRUCTOS.items()}
todos=sorted({i for c in CFG.values() for i in c["items"]})
df,_=pyreadstat.read_sav(str(cfg.SAV),
      usecols=["CNT","SENWT","LANGTEST_QQQ"]+list(CONSTRUCTOS)+todos)
G=pd.read_csv(str(cfg.DERIVED / "alfa_por_grupo_lengua.csv"))
Q=pd.read_csv(str(cfg.DERIVED / "contrafactico_final.csv")); sup=set(zip(Q.constructo,Q.CNT))
UMBR=[np.inf,2.5,2.0,1.5,1.0]
fil=[]
for k,c in CFG.items():
    t0=time.time(); items,inv=c["items"],c["inv"]
    d=df[["CNT","SENWT","LANGTEST_QQQ"]+items].copy()
    crudo=d[items].where(d[items].isin([1,2,3,4,5]))
    for j,it in enumerate(items):
        v=d[it].where(d[it].between(1,5)); d[it]=(5-v) if inv[j] else (v-1)
    vale=d[items].notna().sum(axis=1)>=3
    d,crudo=d[vale].reset_index(drop=True),crudo[vale].reset_index(drop=True)
    d=d[~PP.straightliners(crudo,items,inv).to_numpy()].reset_index(drop=True)
    P=[items[q] for q in range(len(items)) if not inv[q]]
    N=[items[q] for q in range(len(items)) if inv[q]]
    # MAD: |media de los directos recodificados - media de los invertidos recodificados|
    mp=d[P].mean(axis=1); mn=d[N].mean(axis=1)
    d["MAD"]=(mp-mn).abs()
    gg=d.groupby(["CNT","LANGTEST_QQQ"]).agg(n=("SENWT","size"),w=("SENWT","sum")).reset_index()
    gg=gg[(gg.n>150)&(gg.w>300)]
    for _,r in gg.iterrows():
        if (k,r.CNT) not in sup: continue
        s=d[(d.CNT==r.CNT)&(d.LANGTEST_QQQ==r.LANGTEST_QQQ)]
        row=dict(constructo=k, etiqueta=c["etq"], CNT=r.CNT, lengua=int(r.LANGTEST_QQQ), n=len(s))
        for u in UMBR:
            ss=s[s.MAD.isna() | (s.MAD<u)]
            row[f"pct_fuera_{u}"]=100*(1-len(ss)/len(s))
            row[f"alfa_{u}"]=PP.alfa_por_formulario(ss[items].to_numpy(float)) if len(ss)>300 else np.nan
        fil.append(row)
    print(f"  {c['etq']:22} [{time.time()-t0:.0f}s]", flush=True)
T=pd.DataFrame(fil); T.to_csv(str(cfg.DERIVED / str(cfg.DERIVED / "alternativa_mad.csv")),index=False)
print()
print("="*100); print("¿BASTA CON QUITAR A LOS RESPONDIENTES INCONSISTENTES? (índice MAD)"); print("="*100)
per=T.groupby(["constructo","CNT"]).agg({**{f"alfa_{u}":"min" for u in UMBR},
                                          **{f"pct_fuera_{u}":"mean" for u in UMBR}}).reset_index()
print(f"celdas suprimidas evaluadas: {len(per)}")
print(f"\n{'umbral MAD':>12} {'% excluido':>12} {'celdas con TODOS los grupos >= 0,60':>38}")
for u in UMBR:
    et = "sin quitar nada" if u==np.inf else f"MAD >= {u}"
    print(f"{et:>12} {T[f'pct_fuera_{u}'].mean():>11.1f}% {int((per[f'alfa_{u}']>=0.60).sum()):>26} / {len(per)}")
print("\n  (recordatorio: con media escala de una sola valencia, 155 de 158)")
