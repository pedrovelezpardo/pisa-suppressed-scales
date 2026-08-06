#!/usr/bin/env python3
"""External-criterion analysis: which valence half retains its relation to criteria outside
the self-report battery.

Each half is fitted separately per country, every student is scored by EAP on both, and the
scores are correlated within country with achievement, ESCS, grade repetition, truancy and
educational expectations, weighted by the final student weight. Correlations are
disattenuated by the square root of each half's marginal reliability.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import sys, time; import numpy as np, pandas as pd, pyreadstat, openpyxl
from pisa_sses import irt as PP
from pisa_sses.pipeline import leer_tabla, CONSTRUCTOS

wb=openpyxl.load_workbook(str(cfg.OECD_TABLES),read_only=True,data_only=True)
def valencias(cl):
    t=leer_tabla(wb,cl); t=t[t.iloc[:,0].astype(str).str.strip()=="International"]
    it,rv,vis=[],[],set()
    for _,r in t.iterrows():
        i=r["Item"]
        if isinstance(i,str) and i.startswith("ST") and i not in vis:
            vis.add(i); it.append(i); rv.append(str(r["Reversed"]).strip().upper()=="R")
    return it,np.array(rv)
CFG={k:dict(items=valencias(v["t_items"])[0], inv=valencias(v["t_items"])[1], etq=v["etq"])
     for k,v in CONSTRUCTOS.items()}
todos=sorted({i for c in CFG.values() for i in c["items"]})
CRIT=["ESCS","REPEAT","SKIPPING","EXPECEDU"]
PVM=[f"PV{i}MATH" for i in range(1,11)]; PVR=[f"PV{i}READ" for i in range(1,11)]
df,_=pyreadstat.read_sav(str(cfg.SAV),
      usecols=["CNT","SENWT","W_FSTUWT"]+CRIT+PVM+PVR+list(CONSTRUCTOS)+todos)
df["MATH"]=df[PVM].mean(axis=1); df["READ"]=df[PVR].mean(axis=1)
df=df.drop(columns=PVM+PVR)
print(f"{len(df):,} filas", flush=True)
CR=["MATH","READ","ESCS","REPEAT","SKIPPING","EXPECEDU"]

def wcorr(x,y,w):
    m=np.isfinite(x)&np.isfinite(y)&np.isfinite(w)
    if m.sum()<200: return np.nan
    x,y,w=x[m],y[m],w[m]
    mx=np.average(x,weights=w); my=np.average(y,weights=w)
    cxy=np.sum(w*(x-mx)*(y-my)); cx=np.sum(w*(x-mx)**2); cy=np.sum(w*(y-my)**2)
    return float(cxy/np.sqrt(cx*cy)) if cx>0 and cy>0 else np.nan

fil=[]
for k,c in CFG.items():
    t0=time.time(); items,inv=c["items"],c["inv"]
    d=df[["CNT","SENWT","W_FSTUWT",k]+items+CR].copy()
    crudo=d[items].where(d[items].isin([1,2,3,4,5]))
    for j,it in enumerate(items):
        v=d[it].where(d[it].between(1,5)); d[it]=(5-v) if inv[j] else (v-1)
    vale=d[items].notna().sum(axis=1)>=3
    d,crudo=d[vale].reset_index(drop=True),crudo[vale].reset_index(drop=True)
    d=d[~PP.straightliners(crudo,items,inv).to_numpy()].reset_index(drop=True)
    i_dir=[q for q in range(len(items)) if not inv[q]]
    i_inv=[q for q in range(len(items)) if inv[q]]
    for cnt,s in d.groupby("CNT"):
        if len(s)<1000: continue
        s=s.reset_index(drop=True); s["_w"]=1.0
        row=dict(constructo=k, etiqueta=c["etq"], CNT=cnt, n=len(s))
        eaps={}
        for etq,ii in (("directa",i_dir),("invertida",i_inv)):
            if len(ii)<2: continue
            sub=[items[q] for q in ii]
            mat,w,codes=PP.patrones(s,sub,"_w")
            keep=~np.isnan(mat).all(axis=1)
            try:
                par=PP.ajustar_grm(mat[keep],w[keep],5,max_iter=60)
            except Exception as e:
                row[f"fiab_{etq}"]=np.nan; continue
            fi=PP.fiabilidad_marginal(par)
            th=np.full(len(mat),np.nan); th[keep]=PP.eap(mat[keep],par)
            eaps[etq]=th[codes]; row[f"fiab_{etq}"]=fi
        for cr in CR:
            for etq in ("directa","invertida"):
                if etq not in eaps: continue
                r=wcorr(eaps[etq], s[cr].to_numpy(float), s.W_FSTUWT.to_numpy())
                f=row.get(f"fiab_{etq}",np.nan)
                row[f"r_{etq}_{cr}"]=r
                row[f"rc_{etq}_{cr}"]=r/np.sqrt(f) if (np.isfinite(r) and np.isfinite(f) and f>0) else np.nan
        fil.append(row)
    pd.DataFrame(fil).to_csv(str(cfg.DERIVED / str(cfg.DERIVED / "criterio_externo.csv")),index=False)
    print(f"  {c['etq']:22} {len(d.groupby('CNT')):>3} países  [{(time.time()-t0)/60:.1f} min]", flush=True)
print("LISTO")
