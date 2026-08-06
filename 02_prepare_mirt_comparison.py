#!/usr/bin/env python3
"""Prepare the data and the reference fits for the comparison against mirt.

Writes one CSV per country with the analytic sample and fits the bifactor model with this
estimator, unweighted, so that mirt is given exactly the same input.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import sys; import numpy as np, pandas as pd, psicometria_pisa as PP, json
IT=[f"ST345Q{i:02d}JA" for i in range(1,11)]
INV=np.array([True,False,True,True,False,False,True,False,False,True])
d0=pd.read_parquet("st345.parquet")
R=np.array(d0[IT].to_numpy(float),copy=True); R[(R<1)|(R>5)]=np.nan
ok=~np.isnan(R); vis=(ok[:,~INV].sum(1)>0)&(ok[:,INV].sum(1)>0)
def idem(M,ext):
    o=~np.isnan(M); mn=np.nanmin(np.where(o,M,np.inf),1); mx=np.nanmax(np.where(o,M,-np.inf),1)
    return (o.sum(1)>=1)&(mn==mx)&np.isin(mn,ext)
base=ok.sum(1)>=3; sl=idem(R,(1,5))&base&vis
C=np.where(INV[None,:],5-R,R-1)
d=pd.DataFrame(C,columns=IT); d["CNT"]=d0.CNT.to_numpy(); d["W"]=1.0
d=d[base&~sl].reset_index(drop=True)
res={}
for cnt in ["PRT","THA"]:
    sub=d[d.CNT==cnt].reset_index(drop=True)
    sub[IT].to_csv(f"mirt_{cnt}.csv", index=False)     # 0..4 con NA
    mat,w,_=PP.patrones(sub, IT, "W")
    p=PP.ajustar_bifactor(mat,w,5,INV,True,15,11,max_iter=200)
    res[cnt]=dict(n=len(sub), omega=PP.omega_metodo(p), it=p["it"], conv=bool(p["converged"]),
                  ag=[round(float(x),4) for x in p["ag"]], am=[round(float(x),4) for x in p["am"]])
    print(cnt, "n=",len(sub), "omega=%.4f"%res[cnt]["omega"], "it=",p["it"])
    print("   a_g:", res[cnt]["ag"]); print("   a_m:", res[cnt]["am"])
json.dump(res, open("nuestro_mirt_ref.json","w"), indent=1)
