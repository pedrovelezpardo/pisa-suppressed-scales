#!/usr/bin/env python3
"""Reproduce the published ANXMAT index from the item parameters in Table 19.A.27.

Establishes the estimator's agreement with the OECD's own scoring: r = 0.999991, median
absolute difference 0.000031, agreement to two decimals for 99.75% of 475,792 students.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import sys

import numpy as np
import pandas as pd
import pyreadstat
from scipy.optimize import brentq

SAV = sys.argv[1] if len(sys.argv) > 1 else str(cfg.SAV)
PAR = sys.argv[2] if len(sys.argv) > 2 else "oecd_params_ANXMAT.csv"
CTE = sys.argv[3] if len(sys.argv) > 3 else str(cfg.DERIVED / "oecd_wle_constantes_2012.csv")

ITEMS = [f"ST292Q0{i}JA" for i in range(1, 7)]
NCAT = 4


def cargar_parametros():
    p = pd.read_csv(PAR)
    p = p[p.iloc[:, 0].astype(str).str.strip() == "International"]
    p = p.set_index("Item").reindex(ITEMS)
    alpha = p["Alpha"].astype(float).to_numpy()
    beta = p["Beta"].astype(float).to_numpy()
    d = p[["Step_1", "Step_2", "Step_3"]].astype(float).to_numpy()
    return alpha, beta, d


def probs(theta, alpha, beta, d, D, signo):
    """(n, NCAT) para un ítem. theta puede ser escalar o vector."""
    th = np.atleast_1d(np.asarray(theta, dtype=float))
    z = np.zeros((len(th), NCAT))
    acc = np.zeros(len(th))
    for k in range(1, NCAT):
        acc = acc + D * alpha * (th - beta + signo * d[k - 1])
        z[:, k] = acc
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def wle_persona(x, obs, alpha, beta, d, D, signo, lo=-6.0, hi=6.0):
    """WLE de Warm (1989): resuelve  dlnL/dtheta + J/(2I) = 0."""
    def ecuacion(th):
        s = 0.0
        I = 0.0
        J = 0.0
        for j in np.where(obs)[0]:
            P = probs(th, alpha[j], beta[j], d[j], D, signo)[0]
            k = np.arange(NCAT)
            Ek = float(P @ k)
            Ek2 = float(P @ (k ** 2))
            Ek3 = float(P @ (k ** 3))
            a = D * alpha[j]
            s += a * (x[j] - Ek)                       # score
            v = Ek2 - Ek ** 2
            I += a ** 2 * v                            # información
            J += a ** 3 * (Ek3 - 3 * Ek * Ek2 + 2 * Ek ** 3)   # derivada de I
        return s + J / (2 * I) if I > 1e-12 else s
    try:
        return brentq(ecuacion, lo, hi, xtol=1e-6)
    except ValueError:
        return lo if ecuacion(lo) < 0 else hi


def main():
    alpha, beta, d = cargar_parametros()
    print("parámetros internacionales publicados (tabla 19.A27):")
    for j, it in enumerate(ITEMS):
        print(f"  {it}  alpha={alpha[j]:.4f}  beta={beta[j]:+.4f}  "
              f"d=({d[j,0]:+.4f}, {d[j,1]:+.4f}, {d[j,2]:+.4f})  suma d={d[j].sum():+.6f}")

    cte = pd.read_csv(CTE).set_index("Scale")
    m0, s0 = float(cte.loc["ANXMAT", "Mean"]), float(cte.loc["ANXMAT", "SD"])
    print(f"\nconstantes de transformación 2012 (tabla 19.A6): media {m0:.6f}  DE {s0:.6f}")

    df, _ = pyreadstat.read_sav(SAV, usecols=["CNT", "W_FSTUWT", "ANXMAT"] + ITEMS)
    # los seis ítems están marcados "R": se invierten antes de escalar, y la categoría
    # más baja del constructo se codifica 0 (informe, p. 380)
    for c in ITEMS:
        df[c] = (4 - df[c]).where(df[c].between(1, 4))
    df = df[df[ITEMS].notna().sum(axis=1) >= 3].reset_index(drop=True)
    print(f"n = {len(df):,}")

    M = df[ITEMS].to_numpy(dtype=float)
    obs = ~np.isnan(M)
    # colapsar a patrones únicos: con 6 ítems y 4 categorías son pocos y el WLE es caro
    key = pd.Series([tuple(np.where(np.isnan(r), -1, r).astype(int)) for r in M])
    codes, uniq = pd.factorize(key)
    U = np.array([[np.nan if v < 0 else float(v) for v in u] for u in uniq])
    print(f"patrones únicos: {len(U):,}")

    ref = df.ANXMAT.to_numpy()
    ok = np.isfinite(ref)
    mejor = None
    for D in (1.0, 1.7):
        for signo in (+1.0, -1.0):
            th = np.array([wle_persona(np.nan_to_num(U[p]), ~np.isnan(U[p]),
                                       alpha, beta, d, D, signo) for p in range(len(U))])
            sc = ((th - m0) / s0)[codes]
            r = np.corrcoef(sc[ok], ref[ok])[0, 1]
            dif = np.abs(sc[ok] - ref[ok])
            print(f"  D={D}  signo d={signo:+.0f}  ->  r = {r:.6f}   "
                  f"|dif| mediana {np.median(dif):.4f}  máx {dif.max():.4f}")
            if mejor is None or r > mejor[0]:
                mejor = (r, D, signo, sc)

    r, D, signo, sc = mejor
    print(f"\nMEJOR: D={D}, signo d={signo:+.0f}, r = {r:.6f}")
    dif = np.abs(sc[ok] - ref[ok])
    print(f"  diferencia absoluta: mediana {np.median(dif):.5f}  P99 {np.percentile(dif,99):.5f}  máx {dif.max():.5f}")
    print(f"  coincidencia a 2 decimales: {100*(dif<0.005).mean():.2f}% de los estudiantes")
    out = df[["CNT", "W_FSTUWT", "ANXMAT"]].copy()
    out["ANXMAT_reproducido"] = sc
    out.to_csv(str(cfg.DERIVED / "anxmat_reproducido.csv"), index=False)

    # ¿dónde se concentra la diferencia? La tabla 19.A27 lista parámetros únicos para
    # algunos grupos país x lengua; aquí sólo se aplicaron los internacionales.
    out["dif"] = np.abs(out.ANXMAT_reproducido - out.ANXMAT)
    peor = out.dropna(subset=["ANXMAT"]).groupby("CNT").dif.agg(["median", "max", "size"])
    peor = peor.sort_values("median", ascending=False)
    print("\n10 países con mayor diferencia mediana (deberían ser los que tienen "
          "parámetros únicos publicados):")
    print(peor.head(10).round(5).to_string())
    print("\n5 con menor diferencia:")
    print(peor.tail(5).round(5).to_string())

    def _medias(x):
        m = x.ANXMAT.notna()
        return pd.Series({
            "oecd": np.average(x.ANXMAT[m], weights=x.W_FSTUWT[m]) if m.any() else np.nan,
            "repro": np.average(x.ANXMAT_reproducido, weights=x.W_FSTUWT),
            "n_oecd": int(m.sum())})
    mp = out.groupby("CNT").apply(_medias, include_groups=False).dropna()
    mp["dif"] = mp.repro - mp.oecd
    print(f"\npaíses con ANXMAT publicado: {len(mp)}")
    print(f"medias país: r = {np.corrcoef(mp.oecd, mp.repro)[0,1]:.6f}   "
          f"|dif| mediana {mp.dif.abs().median():.5f}  máx {mp.dif.abs().max():.5f} "
          f"({mp.dif.abs().idxmax()})")
    mp.round(5).to_csv(str(cfg.DERIVED / "anxmat_medias_pais_repro.csv"))
    print("\nlisto -> anxmat_reproducido.csv, anxmat_medias_pais_repro.csv")


if __name__ == "__main__":
    main()
