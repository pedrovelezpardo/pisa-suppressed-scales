#!/usr/bin/env python3
"""Analysis pipeline for the seven social-and-emotional-skills scales of the PISA 2022
Student Questionnaire (ASSERAGR, COOPAGR, CURIOAGR, EMOCOAGR, EMPATAGR, PERSEVAGR,
STRESAGR).

For each construct the pipeline reads item valences and the official straightlining rates
from the Chapter 19 annex tables, applies the OECD exclusion rules, and fits:

  - a grouped bifactor model with a method factor on the reverse-worded items;
  - the same model per country, twice, once excluding extreme straightliners and once
    including them, both from cold starts, so the robustness contrast comes from a single
    run;
  - separate unidimensional models for each valence half, from which the half-scale
    reliabilities are obtained;
  - country-by-language groups where a country has more than one, using the OECD's own
    grouping rule.

It also computes Cronbach's alpha in the form reported in Table 19.A.11, the alpha of a
hypothetical single-valence form, weighted country means of reading, mathematics and ESCS,
and the general-factor EAP on the international metric.

Results are written after each construct, so an interrupted run loses at most the construct
in progress.

Excluded by design: BELONG (ST034) and BULLIED (ST038), which are the target scales of a
separate preregistered study.
"""
import os
import re
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import irt as PP

# --------------------------------------------------------------------- config
MIN_N = 1000        # minimum students per country for the two-dimensional fit. Lowering it
                    # only adds countries; the threshold can be raised post hoc.
MAX_ITER_PAIS = 60
NG, NM = 15, 11

CONSTRUCTOS = {
    "ASSERAGR":  dict(bloque="ST305", t_items="19.A32", t_sl="19.A33", etq="Asertividad"),
    "COOPAGR":   dict(bloque="ST309", t_items="19.A34", t_sl="19.A35", etq="Cooperación"),
    "CURIOAGR":  dict(bloque="ST301", t_items="19.A36", t_sl="19.A37", etq="Curiosidad"),
    "EMOCOAGR":  dict(bloque="ST313", t_items="19.A38", t_sl="19.A39", etq="Control emocional"),
    "EMPATAGR":  dict(bloque="ST303", t_items="19.A40", t_sl="19.A41", etq="Empatía"),
    "PERSEVAGR": dict(bloque="ST307", t_items="19.A42", t_sl="19.A43", etq="Perseverancia"),
    "STRESAGR":  dict(bloque="ST345", t_items="19.A44", t_sl="19.A45", etq="Resistencia al estrés"),
}

NOM = {
    "Albania": "ALB", "United Arab Emirates": "ARE", "Argentina": "ARG",
    "Australia": "AUS", "Austria": "AUT", "Belgium": "BEL", "Bulgaria": "BGR",
    "Brazil": "BRA", "Brunei Darussalam": "BRN", "Canada": "CAN", "Switzerland": "CHE",
    "Chile": "CHL", "Colombia": "COL", "Costa Rica": "CRI", "Czech Republic": "CZE",
    "Germany": "DEU", "Denmark": "DNK", "Dominican Republic": "DOM", "Spain": "ESP",
    "Estonia": "EST", "Finland": "FIN", "France": "FRA", "United Kingdom": "GBR",
    "Georgia": "GEO", "Greece": "GRC", "Guatemala": "GTM", "Hong Kong (China)": "HKG",
    "Croatia": "HRV", "Hungary": "HUN", "Indonesia": "IDN", "Ireland": "IRL",
    "Iceland": "ISL", "Israel": "ISR", "Italy": "ITA", "Jamaica": "JAM",
    "Jordan": "JOR", "Japan": "JPN", "Kazakhstan": "KAZ", "Korea": "KOR",
    "Kosovo": "KSV", "Lithuania": "LTU", "Latvia": "LVA", "Macao (China)": "MAC",
    "Morocco": "MAR", "Republic of Moldova": "MDA", "Mexico": "MEX",
    "North Macedonia": "MKD", "Malta": "MLT", "Mongolia": "MNG", "Montenegro": "MNE",
    "Malaysia": "MYS", "Netherlands": "NLD", "Norway": "NOR", "New Zealand": "NZL",
    "Panama": "PAN", "Peru": "PER", "Philippines": "PHL", "Poland": "POL",
    "Portugal": "PRT", "Palestinian Authority": "PSE", "Qatar": "QAT",
    "Baku (Azerbaijan)": "QAZ", "Ukrainian regions (18 of 27)": "QUR",
    "Romania": "ROU", "Saudi Arabia": "SAU", "Singapore": "SGP", "El Salvador": "SLV",
    "Serbia": "SRB", "Slovak Republic": "SVK", "Slovenia": "SVN", "Sweden": "SWE",
    "Chinese Taipei": "TAP", "Thailand": "THA", "Türkiye": "TUR", "Turkey": "TUR",
    "Uruguay": "URY", "United States": "USA", "Uzbekistan": "UZB", "Viet Nam": "VNM",
    # The Chapter 19 tables spell some economies with a hyphen rather than parentheses.
    "Hong Kong - China": "HKG", "Macao - China": "MAC", "Baku - Azerbaijan": "QAZ",
    "Cambodia": "KHM", "Paraguay": "PRY", "Cyprus": "CYP", "Ukraine": "QUR",
}

# table rows that are not economies and should not raise a name-matching warning
NO_PAIS = ("OECD countries", "Partner countries/economies", "Country/economy", "nan", "")

LATAM = ["ARG", "BRA", "CHL", "COL", "CRI", "DOM", "GTM", "JAM", "MEX",
         "PAN", "PER", "SLV", "URY"]


# ------------------------------------------------------- lectura de las tablas
def _norm(s):
    return re.sub(r"[^0-9A-Za-z]", "", str(s)).upper().replace("TABLE", "")


def leer_tabla(wb, clave):
    m = {_norm(n): n for n in wb.sheetnames}
    ws = wb[m[_norm("Table " + clave)]]
    filas = []
    for row in ws.iter_rows(values_only=True):
        c = list(row)
        while c and (c[-1] is None or str(c[-1]).strip() == ""):
            c.pop()
        filas.append(c)
    h = next((i for i, f in enumerate(filas)
              if sum(1 for x in f if x not in (None, "")) >= 2), 0)
    cab = [str(x) for x in filas[h]]
    cuerpo = filas[h + 1:]
    ancho = max([len(cab)] + [len(f) for f in cuerpo]) if cuerpo else len(cab)
    cab += [f"col{i}" for i in range(len(cab), ancho)]
    cuerpo = [f + [None] * (ancho - len(f)) for f in cuerpo]
    return pd.DataFrame(cuerpo, columns=cab).dropna(how="all")


# ------------------------------------------------------------------- análisis
def _spearman_parcial(y, x, z):
    """Correlación parcial de Spearman: Pearson entre los residuos de los rangos."""
    import numpy.linalg as la
    from scipy.stats import pearsonr
    r = lambda v: pd.Series(np.asarray(v, dtype=float)).rank().to_numpy()
    A = np.c_[np.ones(len(y)), r(z)]
    e1 = r(y) - A @ la.lstsq(A, r(y), rcond=None)[0]
    e2 = r(x) - A @ la.lstsq(A, r(x), rcond=None)[0]
    return pearsonr(e1, e2)


def correr(sav, xlsx, salida=".", constructos=None, min_n=MIN_N, max_iter_pais=None,
           verbose=True):
    """Corre el análisis y guarda después de CADA constructo.

    `max_iter_pais` caps the EM iterations of the country-level fits and trades time against
    convergence. At 60 the median country converges in 32 iterations (90th percentile 40).
    Curiosity and Empathy need more; the effect of the cap on the reported rank correlations
    was measured at about 0.03.
    """
    max_iter_pais = max_iter_pais or MAX_ITER_PAIS
    import openpyxl
    import pyreadstat

    os.makedirs(salida, exist_ok=True)
    cons = {k: v for k, v in CONSTRUCTOS.items()
            if constructos is None or k in constructos}
    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)

    lin = []

    def pr(*a):
        t = " ".join(str(x) for x in a)
        if verbose:
            print(t, flush=True)
        lin.append(t)

    def guardar():
        with open(os.path.join(salida, "sel7_registro.txt"), "w") as f:
            f.write("\n".join(lin) + "\n")

    pr("=" * 78)
    pr("BATERÍA SOCIOEMOCIONAL DE PISA 2022 — siete constructos")
    pr("=" * 78)

    cfg, sl_of = {}, {}
    for k, c in cons.items():
        t = leer_tabla(wb, c["t_items"])
        t = t[t.iloc[:, 0].astype(str).str.strip() == "International"]
        items = [str(x) for x in t["Item"] if isinstance(x, str)]
        inv = np.array([str(x).strip().upper() == "R" for x in t["Reversed"]])
        cfg[k] = dict(items=items, inv=inv, **c)
        s = leer_tabla(wb, c["t_sl"])
        s.columns = ["pais", "N", "pct_sl", "pct_pocas"][:len(s.columns)]
        s["pais"] = s.pais.astype(str).str.strip()
        s["CNT"] = s.pais.map(NOM)
        s["pct_sl"] = pd.to_numeric(s.pct_sl, errors="coerce")
        huerf = sorted({p for p in s.pais[s.CNT.isna() & s.pct_sl.notna()]
                        if p not in NO_PAIS and not p.startswith("Note")})
        if huerf:
            pr(f"  [AVISO] {c['etq']}: nombres sin código ISO3, se pierden del análisis: "
               + ", ".join(huerf))
        sl_of[k] = s.dropna(subset=["CNT", "pct_sl"]).groupby("CNT").pct_sl.mean()
        pr(f"  {c['etq']:22} {len(items):>2} ítems, {int(inv.sum()):>2} invertidos")

    todos = sorted({i for c in cfg.values() for i in c["items"]})
    pr(f"\nleyendo el .SAV ({len(todos)} ítems + {len(cons)} índices) ...")
    LECT = [f"PV{i}READ" for i in range(1, 11)]
    MATE = [f"PV{i}MATH" for i in range(1, 11)]
    df, _ = pyreadstat.read_sav(
        sav, usecols=["CNT", "SENWT", "W_FSTUWT", "ESCS", "LANGTEST_QQQ"] + LECT + MATE
        + list(cons) + todos)
    pr(f"  {len(df):,} filas")
    # Weighted country means of reading, mathematics and ESCS. Reading achievement is the
    # most robust individual-level predictor of inconsistent responding (Michaelides,
    # Konstantinidou, Ivanova & Steinmann, 2026), so country-level associations are also
    # reported net of it.
    _l = df.assign(_r=df[LECT].mean(axis=1), _m=df[MATE].mean(axis=1))
    def _medias(g):
        w = g.W_FSTUWT.to_numpy()
        out = {"lectura": np.average(g._r, weights=w),
               "matematicas": np.average(g._m, weights=w)}
        e = g.ESCS.notna()
        out["escs"] = (np.average(g.ESCS[e], weights=w[e.to_numpy()])
                       if e.any() else np.nan)
        return pd.Series(out)
    CONTEXTO = _l.groupby("CNT").apply(_medias, include_groups=False)
    CONTEXTO.to_csv(os.path.join(salida, "sel7_contexto_pais.csv"))
    LECTURA = CONTEXTO.lectura
    df = df.drop(columns=LECT + MATE + ["W_FSTUWT", "ESCS"])

    resumen, porpais, paritem, porlengua = [], [], [], []
    for k, c in cfg.items():
        t0 = time.time()
        items, inv = c["items"], c["inv"]
        d = df[["CNT", "SENWT", "LANGTEST_QQQ", k] + items].copy()
        crudo = d[items].where(d[items].isin([1, 2, 3, 4, 5]))   # ANTES de invertir
        for j, it in enumerate(items):
            v = d[it].where(d[it].between(1, 5))
            d[it] = (5 - v) if inv[j] else (v - 1)      # alto = más del constructo
        vale = d[items].notna().sum(axis=1) >= 3
        d = d[vale].reset_index(drop=True)
        crudo = crudo[vale].reset_index(drop=True)
        n_bruto = len(d)
        # Applied to `crudo`, the raw responses. See irt.straightliners.
        sl = PP.straightliners(crudo, items, inv)
        d_con = d                                        # CON straightliners dentro
        d = d[~sl.to_numpy()].reset_index(drop=True)     # SIN ellos: la calibración base

        pais_con = d.groupby("CNT")[k].apply(lambda x: x.notna().mean() > 0.01)
        mat, w, _ = PP.patrones(d, items, "SENWT")
        par = PP.ajustar_bifactor(mat, w, 5, inv, True, NG, NM, max_iter=25)
        om_global = PP.omega_metodo(par)
        # Country means of the general factor on the international metric: everyone is
        # scored with the grouped parameters, so the means are comparable across countries.
        # Means from the country-specific calibrations are not, absent metric linking.
        _, _, codes = PP.patrones(d, items, "SENWT")
        d["_eap"] = PP.eap_bifactor(mat, par)[codes]
        EAPI = d.groupby("CNT").apply(
            lambda g: pd.Series({"media": np.average(g._eap, weights=g.SENWT),
                                 "de": float(np.sqrt(np.average(
                                     (g._eap - np.average(g._eap, weights=g.SENWT)) ** 2,
                                     weights=g.SENWT)))}), include_groups=False)

        # When the reverse-worded items are the majority (Emotional control, 7 of 10) the
        # method factor is defined over most of the items and stops being distinguishable
        # from the general factor. The alternative parameterisation, with the method factor
        # on the minority valence, is fitted alongside.
        alterna = bool(inv.sum() > len(items) / 2)
        if alterna:
            pr(f"  [ALTERNA] {c['etq']}: {int(inv.sum())} de {len(items)} ítems son "
               f"invertidos; se ajusta también con el factor de método sobre los directos")

        por_cnt = {cnt: sub for cnt, sub in d_con.groupby("CNT")}
        grupos = [(cnt, sub) for cnt, sub in d.groupby("CNT") if len(sub) >= min_n]
        oms, conv, diag = {}, {}, {}
        for i, (cnt, sub) in enumerate(grupos, 1):
            m2, w2, _ = PP.patrones(sub, items, "SENWT")
            p2 = PP.ajustar_bifactor(m2, w2, 5, inv, True, NG, NM,
                                     max_iter=max_iter_pais)
            oms[cnt] = PP.omega_metodo(p2)
            conv[cnt] = p2["converged"]
            diag[cnt] = {q: p2[q] for q in ("it", "n_ag_en_cota", "n_am_en_cota",
                                            "ag_med_inv", "ag_med_dir", "am_med_inv")}
            # Sum of squared general loadings over each half. Unlike omega this is not
            # censored, and unlike the individual loadings it remains identified in
            # degenerate fits: against mirt it gives 0.146 vs 0.141 where the item-by-item
            # loadings, all at zero, correlate -0.26 between estimators.
            _m = np.asarray(inv)
            _ag2i = float((p2["ag"][_m] ** 2).sum())
            _ag2d = float((p2["ag"][~_m] ** 2).sum())
            diag[cnt].update(n_sin_sl=len(sub), ll=p2["ll"],
                             suma_ag2_invertidos=_ag2i, suma_ag2_directos=_ag2d,
                             razon_ag2_inv_dir=_ag2i / _ag2d if _ag2d > 0 else np.nan)
            diag[cnt].update(media_eap_intl=float(EAPI.media.get(cnt, np.nan)),
                             de_eap_intl=float(EAPI.de.get(cnt, np.nan)))

            # --- internal consistency and reliability of each valence half: the alpha of a
            # k-item form, comparable with the 0.60 threshold, and the model's marginal
            # reliability
            Xc = sub[items].to_numpy(dtype=float)
            wc = sub["SENWT"].to_numpy()
            i_dir = [q for q in range(len(items)) if not inv[q]]
            i_inv = [q for q in range(len(items)) if inv[q]]
            diag[cnt].update(
                alfa_forma=PP.alfa_por_formulario(Xc),      # the Table 19.A.11 quantity
                alfa_forma_sb=PP.alfa_pares_sb(Xc, wc, 5),  # fallback for small groups
                alfa_par_todos=PP.alfa_pares(Xc, wc),
                alfa_par_directos=PP.alfa_pares(Xc[:, i_dir], wc) if len(i_dir) > 1 else np.nan,
                alfa_par_invertidos=PP.alfa_pares(Xc[:, i_inv], wc) if len(i_inv) > 1 else np.nan)
            for etq, ii in (("directos", i_dir), ("invertidos", i_inv)):
                if len(ii) < 2:
                    continue
                mm = m2[:, ii]
                keep = ~np.isnan(mm).all(axis=1)
                try:
                    gg = PP.ajustar_grm(mm[keep], w2[keep], 5, max_iter=60)
                    diag[cnt].update({f"a_med_{etq}": float(np.median(gg["a"])),
                                      f"fiab_{etq}": PP.fiabilidad_marginal(gg),
                                      f"conv_grm_{etq}": bool(gg["converged"])})
                except Exception as e:                       # no debe pasar; que no rompa
                    diag[cnt].update({f"a_med_{etq}": np.nan, f"fiab_{etq}": np.nan})
                    print(f"      [aviso] GRM {etq} falló en {cnt}: {e}", flush=True)

            # (a) the same calibration with straightliners retained, fitted cold so the
            #     contrast is not anchored to the previous solution.
            sc = por_cnt[cnt]
            m3, w3, _ = PP.patrones(sc, items, "SENWT")
            p3 = PP.ajustar_bifactor(m3, w3, 5, inv, True, NG, NM,
                                     max_iter=max_iter_pais)
            diag[cnt].update(omega_con_sl=PP.omega_metodo(p3), n_con_sl=len(sc),
                             n_straightliners=len(sc) - len(sub),
                             convergio_con_sl=p3["converged"],
                             ag_med_inv_con_sl=p3["ag_med_inv"])

            # (b) alternative parameterisation when the reverse-worded items are the majority
            if alterna:
                p4 = PP.ajustar_bifactor(m2, w2, 5, ~inv, True, NG, NM,
                                         max_iter=max_iter_pais)
                diag[cnt].update(omega_alterno=PP.omega_metodo(p4),
                                 ag_med_inv_alterno=p4["ag_med_inv"],
                                 ag_med_dir_alterno=p4["ag_med_dir"],
                                 convergio_alterno=p4["converged"])

            # (c) parameters for all items, so RMSD, linking or item-level figures do not
            #     require refitting
            for jj, it_ in enumerate(items):
                fila = dict(constructo=k, CNT=cnt, item=it_, invertido=bool(inv[jj]),
                            a_g=float(p2["ag"][jj]), a_m=float(p2["am"][jj]))
                fila.update({f"c_{q+1}": float(p2["c"][jj][q])
                             for q in range(p2["c"].shape[1])})
                paritem.append(fila)

            if verbose and i % 5 == 0:
                print(f"      {c['etq'][:20]:20} {i:>3}/{len(grupos)}", flush=True)
        pd.DataFrame(paritem).to_csv(
            os.path.join(salida, "sel7_parametros_item.csv"), index=False)

        # --- country-by-language groups where a country has more than one large group.
        # Within-country contrast separating the language version of the instrument from
        # country-level response style.
        gl = d.groupby(["CNT", "LANGTEST_QQQ"]).size()
        gl = gl[gl >= min_n]
        multi = gl.reset_index().groupby("CNT").size()
        multi = list(multi[multi > 1].index)
        if multi:
            pr(f"  [LENGUA] {c['etq']}: países con dos o más grupos de lengua grandes: "
               + ", ".join(multi))
        for cnt in multi:
            for lg in gl.loc[cnt].index:
                sg = d[(d.CNT == cnt) & (d.LANGTEST_QQQ == lg)].reset_index(drop=True)
                mg, wg, _ = PP.patrones(sg, items, "SENWT")
                pg = PP.ajustar_bifactor(mg, wg, 5, inv, True, NG, NM,
                                         max_iter=max_iter_pais)
                Xg = sg[items].to_numpy(dtype=float)
                i_dir = [q for q in range(len(items)) if not inv[q]]
                i_inv = [q for q in range(len(items)) if inv[q]]
                porlengua.append(dict(
                    constructo=k, etiqueta=c["etq"], CNT=cnt, lengua=int(lg), n=len(sg),
                    omega=PP.omega_metodo(pg), convergio=pg["converged"], it=pg["it"],
                    ag_med_inv=pg["ag_med_inv"], ag_med_dir=pg["ag_med_dir"],
                    suma_ag2_invertidos=float((pg["ag"][inv] ** 2).sum()),
                    suma_ag2_directos=float((pg["ag"][~inv] ** 2).sum()),
                    alfa_forma=PP.alfa_por_formulario(Xg),
                    alfa_forma_sb=PP.alfa_pares_sb(Xg, sg.SENWT.to_numpy(), 5),
                    alfa_par_directos=PP.alfa_pares(Xg[:, i_dir], sg.SENWT.to_numpy()),
                    alfa_par_invertidos=PP.alfa_pares(Xg[:, i_inv], sg.SENWT.to_numpy())))
        if porlengua:
            pd.DataFrame(porlengua).to_csv(
                os.path.join(salida, "sel7_por_grupo_lengua.csv"), index=False)

        S = pd.Series(oms, name="omega")
        Scon = pd.Series({q: v["omega_con_sl"] for q, v in diag.items()}, name="omega_con")
        j = pd.concat([S, Scon, sl_of[k].rename("sl")], axis=1).dropna()
        r_sl = spearmanr(j.omega, j.sl).statistic if len(j) > 10 else np.nan
        # la misma correlación con los straightliners DENTRO de la calibración: es la
        # prueba de robustez del piloto, y ahora sale de la misma corrida
        r_sl_con = spearmanr(j.omega_con, j.sl).statistic if len(j) > 10 else np.nan
        r_alt = np.nan
        if alterna:
            Salt = pd.Series({q: v["omega_alterno"] for q, v in diag.items()})
            ja = pd.concat([Salt.rename("oa"), sl_of[k].rename("sl")], axis=1).dropna()
            r_alt = spearmanr(ja.oa, ja.sl).statistic if len(ja) > 10 else np.nan
        for cnt, row in j.iterrows():
            porpais.append(dict(constructo=k, etiqueta=c["etq"], CNT=cnt,
                                omega=row.omega, sl_oecd=row.sl,
                                con_indice=bool(pais_con.get(cnt, False)),
                                convergio=conv.get(cnt), **diag.get(cnt, {})))
        resumen.append(dict(constructo=k, etiqueta=c["etq"], n_items=len(items),
                            n_invertidos=int(inv.sum()), omega_global=om_global,
                            n_analitico=n_bruto, n_straightliners=int(sl.sum()),
                            paises=len(pais_con), sin_indice=int((~pais_con).sum()),
                            pct_sin=100 * float((~pais_con).mean()),
                            spearman_omega_sl=r_sl,
                            spearman_omega_CON_sl=r_sl_con,
                            spearman_omega_alterno=r_alt,
                            omega_mediana_sin_sl=float(S.median()),
                            omega_mediana_con_sl=float(Scon.median()),
                            paises_ajustados=len(S),
                            paises_convergidos=int(sum(conv.values())),
                            paises_con_carga_en_cota=int(sum(
                                v["n_ag_en_cota"] > 0 for v in diag.values())),
                            max_iter_pais=max_iter_pais,
                            minutos=(time.time() - t0) / 60))

        pd.DataFrame(porpais).to_csv(os.path.join(salida, "sel7_por_pais.csv"), index=False)
        pd.DataFrame(resumen).to_csv(os.path.join(salida, "sel7_por_constructo.csv"),
                                     index=False)
        pr(f"\n  [GUARDADO] {c['etq']}: omega={om_global:.3f}  "
           f"sin índice {int((~pais_con).sum())}/{len(pais_con)}  "
           f"Spearman(omega, straightlining) = {r_sl:+.3f} "
           f"[con straightliners dentro: {r_sl_con:+.3f}]  "
           f"({len(S)} países, {int(sum(conv.values()))} convergidos)  "
           f"[{(time.time()-t0)/60:.1f} min]")
        guardar()

    T = pd.DataFrame(resumen).sort_values("pct_sin", ascending=False)
    pr("\n" + "-" * 78)
    pr("RESULTADO 1 — réplica a nivel de país, una por constructo")
    pr("-" * 78)
    pr(T[["etiqueta", "n_invertidos", "omega_global", "spearman_omega_sl",
          "paises_ajustados", "paises_convergidos"]]
      .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    ok = T.spearman_omega_sl.dropna()
    if len(ok):
        pr(f"\n  Spearman positivo en {int((ok > 0).sum())} de {len(ok)} constructos; "
           f"mediana {ok.median():+.3f}")

    pr("\n" + "-" * 78)
    pr("RESULTADO 2 — predicción a nivel de constructo")
    pr("-" * 78)
    pr(T[["etiqueta", "omega_global", "sin_indice", "paises", "pct_sin"]]
      .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    d2 = T.dropna(subset=["omega_global"])
    if len(d2) >= 5:
        rs, ps = spearmanr(d2.omega_global, d2.pct_sin)
        pr(f"\n  omega_global vs. % sin índice: Spearman = {rs:+.3f} (p = {ps:.3f}, "
           f"n = {len(d2)} constructos)")
        pr("  NOTA: con siete constructos no hay poder. Esta prueba es descriptiva;")
        pr("  la que sostiene el mecanismo es la de nivel de país, arriba.")

    P = pd.DataFrame(porpais)
    if len(P):
        P["lectura_pais"] = P.CNT.map(LECTURA)
        pr("\n" + "-" * 78)
        pr("PRUEBA DE ROBUSTEZ — straightliners dentro y fuera de la calibración")
        pr("-" * 78)
        pr("  Si la asociación viviera de tener a los straightliners dentro del ajuste,")
        pr("  al sacarlos tendría que desplomarse. Las dos columnas salen de la misma")
        pr("  corrida y de ajustes en frío, no encadenados.")
        for _, r2 in T.iterrows():
            if not np.isfinite(r2.spearman_omega_sl):
                continue
            pr(f"  {r2.etiqueta:22} sin straightliners {r2.spearman_omega_sl:+.3f}   "
               f"con ellos dentro {r2.spearman_omega_CON_sl:+.3f}   "
               f"(omega mediana {r2.omega_mediana_sin_sl:.3f} vs "
               f"{r2.omega_mediana_con_sl:.3f})")

        pr("\n" + "-" * 78)
        pr("CONTROL DEL CONFUSOR DE RENDIMIENTO LECTOR")
        pr("-" * 78)
        pr("  La media de lectura del país predice a la vez omega y el straightlining.")
        pr("  La columna 'parcial' es lo que queda de la asociación al controlarla.")
        for k2, g2 in P.groupby("constructo"):
            g2 = g2.dropna(subset=["lectura_pais", "sl_oecd", "omega"])
            if len(g2) < 15:
                continue
            b = spearmanr(g2.omega, g2.sl_oecd).statistic
            rl = spearmanr(g2.omega, g2.lectura_pais).statistic
            pa = _spearman_parcial(g2.omega, g2.sl_oecd, g2.lectura_pais)
            pr(f"  {g2.etiqueta.iloc[0]:22} n={len(g2):>2}  bruta {b:+.3f}   "
               f"omega~lectura {rl:+.3f}   parcial {pa.statistic:+.3f} (p={pa.pvalue:.4f})")
        n_cota = int((P.get("n_ag_en_cota", pd.Series(0, index=P.index)) > 0).sum())
        pr(f"\n  [CENSURA] ajustes con al menos una carga general pegada a su cota: "
           f"{n_cota} de {len(P)}. En ellos omega es un valor censurado, no una")
        pr("  estimación puntual: ordena bien pero no se puede reportar como 'x % de")
        pr("  varianza de método'. Reportar en su lugar a_g de los ítems invertidos.")
        pr("\n  [VALENCIA MINORITARIA] Cuando los ítems invertidos son MAYORÍA —control")
        pr("  emocional, 7 de 10— el factor de método se define sobre la mayoría de los")
        pr("  ítems y deja de ser distinguible del general. La corrida del 3 de agosto de")
        pr("  2026 lo zanjó: con el método sobre los 7 invertidos, omega da Spearman +0,389")
        pr("  con el straightlining y AUC 0,511 contra la supresión —el azar exacto—; con el")
        pr("  método sobre los 3 DIRECTOS, +0,747 y AUC 0,954. La regla es que el factor de")
        pr("  método va sobre la valencia MINORITARIA, sea cual sea. Para control emocional")
        pr("  se reporta `omega_alterno`, no `omega`.")
        pr("\n--- AMÉRICA LATINA: constructos sin índice publicado ---")
        for cnt in LATAM:
            sub = P[P.CNT == cnt]
            if len(sub):
                pr(f"  {cnt}: {int((~sub.con_indice).sum())} de {len(sub)} constructos "
                   f"sin índice   omega mediana {sub.omega.median():.3f}")
    guardar()
    return T, P
