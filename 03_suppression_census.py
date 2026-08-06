#!/usr/bin/env python3
"""Census of suppression, separating scales a country did not administer from scales it
administered and whose index was withheld.

Counts 162 of 513 administered country-by-construct cells without a published index; of
these, 158 appear in Table 19.A.14, the remaining four being withheld under the
international-parameter criterion rather than the alpha criterion.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import pyreadstat, numpy as np, pandas as pd
BLQ = {"ASSERAGR":"ST305","COOPAGR":"ST309","CURIOAGR":"ST301","EMOCOAGR":"ST313",
       "EMPATAGR":"ST303","PERSEVAGR":"ST307","STRESAGR":"ST345"}
ETQ = dict(zip(BLQ,["Asertividad","Cooperación","Curiosidad","Control emocional","Empatía","Perseverancia","Resistencia al estrés"]))
_,m = pyreadstat.read_sav(str(cfg.SAV), metadataonly=True)
items = {k:[c for c in m.column_names if c.startswith(b)] for k,b in BLQ.items()}
cols = ["CNT"]+list(BLQ)+[c for v in items.values() for c in v]
df,_ = pyreadstat.read_sav(str(cfg.SAV), usecols=cols)
out=[]
for k,b in BLQ.items():
    it = items[k]
    resp = df[it].apply(lambda c: c.between(1,5)).sum(axis=1)   # nº de ítems válidos
    g = df.assign(_r=resp>=3, _i=df[k].notna()).groupby("CNT")[["_r","_i"]].mean()
    admin = g._r > 0.05          # el país aplicó el bloque
    pub   = g._i > 0.01          # publicó el índice
    out.append(dict(constructo=k, etiqueta=ETQ[k],
                    aplicaron=int(admin.sum()),
                    suprimidos=int((admin & ~pub).sum()),
                    pct_sup=100*float((admin&~pub).sum()/admin.sum()),
                    no_aplicaron=int((~admin).sum()),
                    publicaron=int((admin&pub).sum()),
                    lista_sup=";".join(sorted(g.index[admin&~pub]))))
    if k=="STRESAGR":
        NOAD = sorted(g.index[~admin]); print("no aplicaron STRESAGR:", NOAD)
T=pd.DataFrame(out).sort_values("pct_sup",ascending=False)
print(T[["etiqueta","aplicaron","publicaron","suprimidos","pct_sup","no_aplicaron"]].to_string(index=False,float_format=lambda x:f"{x:.1f}"))
print(f"\nTOTAL celdas administradas: {T.aplicaron.sum()}  suprimidas: {T.suprimidos.sum()} "
      f"({100*T.suprimidos.sum()/T.aplicaron.sum():.1f}%)")
T.to_csv(str(cfg.DERIVED / "supresion_autoritativa.csv"),index=False)
