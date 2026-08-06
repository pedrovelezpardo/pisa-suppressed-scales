#!/usr/bin/env python3
"""Item response models and reliability estimators for PISA questionnaire scales.

Implemented without external psychometric dependencies (numpy, pandas and scipy only).

Models
    Graded response model (Samejima, 1969)
    Generalised partial credit model (Muraki, 1992)
    Bifactor model with a method factor on a designated subset of items

Scoring
    Expected a posteriori (EAP); weighted likelihood estimation (Warm, 1989)

Invariance and linking
    Root mean square deviance (RMSD) item fit by group
    Mean/mean and Stocking-Lord linking

Reliability under within-construct matrix sampling
    Cronbach's alpha averaged within administered item sets
    Cronbach's alpha from the pairwise covariance matrix
    Marginal reliability from test information

Validation
    The grouped GRM reproduces the published ANXMAT index at r = 0.9917. Using the
    published item parameters (Technical Report, Table 19.A.27), PCM + WLE reproduces it at
    r = 0.999991, agreeing to two decimals for 99.75% of 475,792 students. Successive steps
    towards the OECD's own specification improve the fit monotonically: GRM+EAP 0.9879,
    GPCM+EAP 0.9891, GRM+WLE 0.9910, GPCM+WLE 0.9951. The bifactor implementation agrees
    with mirt at r = 1.0000 on every loading in a well-conditioned country fit.

Conventions that are not obvious from the Technical Report and were resolved empirically
    D = 1 for the trend scales linked to PISA 2012, which use the Rasch and partial credit
    models; D = 1.7 applies to the 2PL and GPCM.
    The step parameter enters with a positive sign: category intersections are
    gamma_j = beta - d_j.
    M-step bounds are required: without them country-level calibrations diverge.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.stats import norm

# --------------------------------------------------------------- cuadratura 1D
NQ1 = 21
QX = np.linspace(-4, 4, NQ1)
QW = norm.pdf(QX)
QW /= QW.sum()


# =============================================================== modelo GRM
def probs_grm(a, b, x, ncat):
    """P(Y=k|theta) de un ítem bajo el modelo de respuesta graduada de Samejima.

    `b` son los umbrales crecientes (ncat-1). Devuelve (len(x), ncat).
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    cum = np.ones((len(x), ncat + 1))
    for k in range(ncat - 1):
        z = np.clip(-a * (x - b[k]), -500.0, 500.0)
        cum[:, k + 1] = 1.0 / (1.0 + np.exp(z))
    cum[:, ncat] = 0.0
    return np.clip(cum[:, :ncat] - cum[:, 1:], 1e-12, 1.0)


def _desempaqueta_grm(p, ncat):
    a = np.exp(p[0])
    b = np.concatenate([[p[1]], p[1] + np.cumsum(np.exp(p[2:]))])
    return a, b


def _m_step_grm(r_kq, ncat):
    def nll(p):
        a, b = _desempaqueta_grm(p, ncat)
        return -np.sum(r_kq.T * np.log(probs_grm(a, b, QX, ncat)))
    p0 = np.concatenate([[0.0, -1.0], np.zeros(ncat - 2)])
    lo = [np.log(0.05), -6.0] + [np.log(1e-3)] * (ncat - 2)
    hi = [np.log(8.00), 6.0] + [np.log(6.0)] * (ncat - 2)
    res = minimize(nll, p0, method="L-BFGS-B", bounds=list(zip(lo, hi)))
    return _desempaqueta_grm(res.x, ncat)


def ajustar_grm(pat, w, ncat, max_iter=60, tol=1e-4):
    """Máxima verosimilitud marginal por EM. `pat` son patrones únicos con NaN."""
    P, J = pat.shape
    obs = ~np.isnan(pat)
    a = np.ones(J)
    b = np.tile(np.linspace(-1.0, 1.0, ncat - 1), (J, 1))
    ll_prev = -np.inf
    for it in range(max_iter):
        L = np.ones((P, NQ1))
        for j in range(J):
            m = obs[:, j]
            L[m] *= probs_grm(a[j], b[j], QX, ncat)[:, pat[m, j].astype(int)].T
        post = L * QW
        marg = post.sum(axis=1)
        post /= marg[:, None]
        ll = float(np.sum(w * np.log(np.clip(marg, 1e-300, None))))
        for j in range(J):
            m = obs[:, j]
            k = pat[m, j].astype(int)
            ww = post[m] * w[m, None]
            r = np.zeros((ncat, NQ1))
            for kk in range(ncat):
                r[kk] = ww[k == kk].sum(axis=0)
            a[j], b[j] = _m_step_grm(r, ncat)
        if abs(ll - ll_prev) < tol * max(1.0, abs(ll_prev)):
            break
        ll_prev = ll
    return dict(fam="grm", a=a, b=b, ncat=ncat, it=it + 1, ll=ll,
                converged=(it + 1) < max_iter)


# ============================================================== modelo GPCM
def probs_gpcm(alpha, beta, d, x, ncat, D=1.0, signo=+1.0):
    """GPCM en la parametrización del informe técnico (fórmulas 19.2-19.3).

    P(X=k) proporcional a exp( sum_{h=1..k} D*alpha*(theta - beta + signo*d_h) ),
    con d_0 = 0 y sum_h d_h = 0.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    z = np.zeros((len(x), ncat))
    acc = np.zeros(len(x))
    for k in range(1, ncat):
        acc = acc + D * alpha * (x - beta + signo * d[k - 1])
        z[:, k] = acc
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(np.clip(z, -500, 500))
    return np.clip(e / e.sum(axis=1, keepdims=True), 1e-12, 1.0)


def _desempaqueta_gpcm(p, ncat):
    alpha = np.exp(np.clip(p[0], -3, 3))
    libres = p[2:]
    d = np.concatenate([libres, [-libres.sum()]])
    return alpha, p[1], d


def _m_step_gpcm(r_kq, ncat):
    def nll(p):
        a, b, d = _desempaqueta_gpcm(p, ncat)
        return -np.sum(r_kq.T * np.log(probs_gpcm(a, b, d, QX, ncat)))
    p0 = np.concatenate([[0.0, 0.0], np.zeros(ncat - 2)])
    lo = [np.log(0.05), -6.0] + [-8.0] * (ncat - 2)
    hi = [np.log(8.00), 6.0] + [8.0] * (ncat - 2)
    res = minimize(nll, p0, method="L-BFGS-B", bounds=list(zip(lo, hi)))
    return _desempaqueta_gpcm(res.x, ncat)


def ajustar_gpcm(pat, w, ncat, max_iter=60, tol=1e-4):
    P, J = pat.shape
    obs = ~np.isnan(pat)
    alpha = np.ones(J)
    beta = np.zeros(J)
    d = np.tile(np.linspace(1.0, -1.0, ncat - 1), (J, 1))
    d[:, -1] = -d[:, :-1].sum(axis=1)
    ll_prev = -np.inf
    for it in range(max_iter):
        L = np.ones((P, NQ1))
        for j in range(J):
            m = obs[:, j]
            L[m] *= probs_gpcm(alpha[j], beta[j], d[j], QX, ncat)[:, pat[m, j].astype(int)].T
        post = L * QW
        marg = post.sum(axis=1)
        post /= marg[:, None]
        ll = float(np.sum(w * np.log(np.clip(marg, 1e-300, None))))
        for j in range(J):
            m = obs[:, j]
            k = pat[m, j].astype(int)
            ww = post[m] * w[m, None]
            r = np.zeros((ncat, NQ1))
            for kk in range(ncat):
                r[kk] = ww[k == kk].sum(axis=0)
            alpha[j], beta[j], d[j] = _m_step_gpcm(r, ncat)
        if abs(ll - ll_prev) < tol * max(1.0, abs(ll_prev)):
            break
        ll_prev = ll
    return dict(fam="gpcm", alpha=alpha, beta=beta, d=d, ncat=ncat, it=it + 1, ll=ll,
                converged=(it + 1) < max_iter)


def curvas(par, j):
    if par["fam"] == "grm":
        return probs_grm(par["a"][j], par["b"][j], QX, par["ncat"])
    return probs_gpcm(par["alpha"][j], par["beta"][j], par["d"][j], QX, par["ncat"])


# ================================================== puntuación unidimensional
def posterior(pat, par):
    obs = ~np.isnan(pat)
    L = np.ones((pat.shape[0], NQ1))
    for j in range(pat.shape[1]):
        m = obs[:, j]
        L[m] *= curvas(par, j)[:, pat[m, j].astype(int)].T
    post = L * QW
    return post / post.sum(axis=1, keepdims=True)


def eap(pat, par):
    return posterior(pat, par) @ QX


def wle(pat, par, iters=40):
    """WLE de Warm (1989), vectorizado sobre patrones.

    Resuelve s(theta) + J(theta)/(2 I(theta)) = 0 por Newton amortiguado, usando -I como
    aproximación de la derivada (actualización de Fisher). Arranca desde el EAP.
    """
    ncat = par["ncat"]
    th = eap(pat, par).astype(float)
    obs = ~np.isnan(pat)
    ks = np.arange(ncat)
    for _ in range(iters):
        s = np.zeros(len(th))
        I = np.zeros(len(th))
        Jd = np.zeros(len(th))
        for j in range(pat.shape[1]):
            m = obs[:, j]
            if not m.any():
                continue
            if par["fam"] == "grm":
                pj = probs_grm(par["a"][j], par["b"][j], th[m], ncat)
                a = par["a"][j]
            else:
                pj = probs_gpcm(par["alpha"][j], par["beta"][j], par["d"][j], th[m], ncat)
                a = par["alpha"][j]
            Ek = pj @ ks
            Ek2 = pj @ (ks ** 2)
            Ek3 = pj @ (ks ** 3)
            s[m] += a * (pat[m, j] - Ek)
            I[m] += a ** 2 * (Ek2 - Ek ** 2)
            Jd[m] += a ** 3 * (Ek3 - 3 * Ek * Ek2 + 2 * Ek ** 3)
        f = s + np.divide(Jd, 2 * I, out=np.zeros_like(Jd), where=I > 1e-9)
        paso = np.divide(f, I, out=np.zeros_like(f), where=I > 1e-9)
        th = np.clip(th + np.clip(paso, -1.0, 1.0), -6.0, 6.0)
        if np.max(np.abs(paso)) < 1e-5:
            break
    return th


def wle_parametros_fijos(pat, alpha, beta, d, ncat, D=1.0, signo=+1.0):
    """WLE con parámetros dados (los publicados por la OCDE), fila a fila.

    Es la rutina con la que se reprodujo ANXMAT a r = 0,999991.
    """
    ks = np.arange(ncat)
    out = np.empty(len(pat))
    for i in range(len(pat)):
        x = pat[i]
        obs = ~np.isnan(x)

        def ecuacion(t):
            s = I = Jd = 0.0
            for j in np.where(obs)[0]:
                P_ = probs_gpcm(alpha[j], beta[j], d[j], np.array([t]), ncat, D, signo)[0]
                Ek = float(P_ @ ks)
                Ek2 = float(P_ @ (ks ** 2))
                Ek3 = float(P_ @ (ks ** 3))
                a = D * alpha[j]
                s += a * (x[j] - Ek)
                I += a ** 2 * (Ek2 - Ek ** 2)
                Jd += a ** 3 * (Ek3 - 3 * Ek * Ek2 + 2 * Ek ** 3)
            return s + Jd / (2 * I) if I > 1e-12 else s
        try:
            out[i] = brentq(ecuacion, -6.0, 6.0, xtol=1e-6)
        except ValueError:
            out[i] = -6.0 if ecuacion(-6.0) < 0 else 6.0
    return out


# ================================================================== bifactor
def cuadratura_2d(ng=15, nm=11):
    xg = np.linspace(-4, 4, ng)
    xm = np.linspace(-3.5, 3.5, nm)
    wg = norm.pdf(xg); wg /= wg.sum()
    wm = norm.pdf(xm); wm /= wm.sum()
    G, M = np.meshgrid(xg, xm, indexing="ij")
    return G.ravel(), M.ravel(), np.outer(wg, wm).ravel()


def probs_bifactor(ag, am, c, tg, tm, ncat):
    """Forma pendiente-intercepto: P(X=k) propto exp(k*u + c_k), u = ag*tg + am*tm."""
    u = ag * tg + am * tm
    z = np.outer(u, np.arange(ncat)) + np.concatenate([[0.0], c])
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(np.clip(z, -500, 500))
    return np.clip(e / e.sum(axis=1, keepdims=True), 1e-12, 1.0)


def ajustar_bifactor(pat, w, ncat, metodo, bifactor=True, ng=15, nm=11,
                     max_iter=40, tol=1e-4, bloque=20000, verbose=False):
    """Bifactor ortogonal: factor general + factor de método en los ítems marcados.

    `metodo` es un vector booleano de longitud J. Con bifactor=False se obtiene el
    modelo unidimensional estimado con EL MISMO código y la MISMA cuadratura, para que
    la comparación no mezcle diferencias de implementación.
    """
    TG, TM, TW = cuadratura_2d(ng, nm)
    nq = len(TW)
    J = pat.shape[1]
    obs = ~np.isnan(pat)
    ag = np.ones(J)
    am = np.where(np.asarray(metodo) & bifactor, 0.4, 0.0)
    c = np.tile(np.linspace(1.0, -1.0, ncat - 1), (J, 1))

    def m_step(r_kq, con_metodo):
        def desemp(p):
            a_ = np.exp(np.clip(p[0], np.log(1e-3), np.log(6.0)))
            m_ = np.exp(np.clip(p[1], -6, np.log(6.0))) if con_metodo else 0.0
            return a_, m_, p[2:]

        def nll(p):
            a_, m_, cc = desemp(p)
            return -np.sum(r_kq.T * np.log(probs_bifactor(a_, m_, cc, TG, TM, ncat)))
        # Symmetric bounds on both loadings. The lower bound on the general loading binds
        # in countries where the reverse-worded items carry no construct information; when
        # it does, omega is censored and `n_ag_en_cota` flags the fit.
        p0 = np.concatenate([[0.0, -1.5], np.linspace(0.5, -0.5, ncat - 1)])
        lo = [np.log(1e-3), -6.0] + [-30.0] * (ncat - 1)
        hi = [np.log(6.00), np.log(6.00)] + [30.0] * (ncat - 1)
        return desemp(minimize(nll, p0, method="L-BFGS-B",
                               bounds=list(zip(lo, hi))).x)

    def paso_e():
        n = len(pat)
        post = np.empty((n, nq))
        cur = [probs_bifactor(ag[j], am[j], c[j], TG, TM, ncat) for j in range(J)]
        for i0 in range(0, n, bloque):
            i1 = min(i0 + bloque, n)
            L = np.ones((i1 - i0, nq))
            for j in range(J):
                m = obs[i0:i1, j]
                if not m.any():
                    continue
                L[m] *= cur[j][:, pat[i0:i1, j][m].astype(int)].T
            pw = L * TW
            post[i0:i1] = pw / pw.sum(axis=1, keepdims=True)
        return post

    ll_prev = -np.inf
    for it in range(max_iter):
        post = paso_e()
        ll = 0.0
        for j in range(J):
            m = obs[:, j]
            k = pat[m, j].astype(int)
            ww = post[m] * w[m, None]
            r = np.zeros((ncat, nq))
            for kk in range(ncat):
                r[kk] = ww[k == kk].sum(axis=0)
            ag[j], am[j], c[j] = m_step(r, bool(metodo[j] and bifactor))
            ll += float(np.sum(r.T * np.log(probs_bifactor(ag[j], am[j], c[j],
                                                           TG, TM, ncat))))
        if verbose:
            print(f"    iter {it+1:2}  ll={ll:,.0f}  a_g {ag.min():.2f}-{ag.max():.2f}"
                  f"  a_m max {am.max():.2f}", flush=True)
        if abs(ll - ll_prev) < tol * max(1.0, abs(ll_prev)):
            break
        ll_prev = ll
    mm = np.asarray(metodo) & bool(bifactor)
    return dict(fam="bifactor", ag=ag, am=am, c=c, ncat=ncat, metodo=np.asarray(metodo),
                TG=TG, TM=TM, TW=TW, it=it + 1, ll=ll, converged=(it + 1) < max_iter,
                # loadings sitting on a bound: when non-zero, omega is censored and should
                # not be read as a point estimate of method variance
                n_ag_en_cota=int((ag[mm] <= 1.001e-3).sum() + (ag[mm] >= 5.99).sum()),
                n_am_en_cota=int((am[mm] >= 5.99).sum()),
                ag_med_inv=float(np.median(ag[mm])) if mm.any() else float("nan"),
                ag_med_dir=float(np.median(ag[~mm])) if (~mm).any() else float("nan"),
                am_med_inv=float(np.median(am[mm])) if mm.any() else float("nan"))


def eap_bifactor(pat, par, bloque=20000):
    """EAP del factor GENERAL, marginalizando sobre el de método."""
    TG, TM, TW = par["TG"], par["TM"], par["TW"]
    nq = len(TW)
    obs = ~np.isnan(pat)
    out = np.empty(len(pat))
    cur = [probs_bifactor(par["ag"][j], par["am"][j], par["c"][j], TG, TM, par["ncat"])
           for j in range(pat.shape[1])]
    for i0 in range(0, len(pat), bloque):
        i1 = min(i0 + bloque, len(pat))
        L = np.ones((i1 - i0, nq))
        for j in range(pat.shape[1]):
            m = obs[i0:i1, j]
            if not m.any():
                continue
            L[m] *= cur[j][:, pat[i0:i1, j][m].astype(int)].T
        pw = L * TW
        out[i0:i1] = (pw / pw.sum(axis=1, keepdims=True)) @ TG
    return out


def omega_metodo(par):
    """Proporción de varianza común de los ítems invertidos que se lleva el método.

    Medida libre de escala, comparable entre países y entre constructos.
    """
    m = par["metodo"]
    if not m.any():
        return np.nan
    ag2 = par["ag"][m] ** 2
    am2 = par["am"][m] ** 2
    return float(am2.sum() / (ag2.sum() + am2.sum()))


# ================================================================ invarianza
def rmsd(pat, w, par):
    """RMSD por ítem entre la curva observada del grupo y la del modelo `par`."""
    post = posterior(pat, par)
    ncat = par["ncat"]
    obs = ~np.isnan(pat)
    out = np.full(pat.shape[1], np.nan)
    for j in range(pat.shape[1]):
        m = obs[:, j]
        if m.sum() == 0:
            continue
        ww = post[m] * w[m, None]
        dq = ww.sum(axis=0)
        dq = dq / dq.sum()
        op = np.zeros((NQ1, ncat))
        k = pat[m, j].astype(int)
        for kk in range(ncat):
            op[:, kk] = ww[k == kk].sum(axis=0)
        op /= np.clip(op.sum(axis=1, keepdims=True), 1e-12, None)
        out[j] = np.sqrt(np.sum(dq[:, None] * (op - curvas(par, j)) ** 2))
    return out


def enlace_mm(par_c, par_0, anclas=None):
    """Enlace media/media. Devuelve (A, B) con theta_internacional = A*theta_c + B.

    Es el ingenuo y se conserva porque es práctica frecuente: con pocos ítems estalla,
    y esa inestabilidad es uno de los resultados del proyecto.
    """
    a_c = par_c["a"] if par_c["fam"] == "grm" else par_c["alpha"]
    a_0 = par_0["a"] if par_0["fam"] == "grm" else par_0["alpha"]
    b_c = par_c["b"] if par_c["fam"] == "grm" else par_c["d"]
    b_0 = par_0["b"] if par_0["fam"] == "grm" else par_0["d"]
    if anclas is None or not np.any(anclas):
        anclas = np.ones(len(a_c), bool)
    A = a_c[anclas].mean() / a_0[anclas].mean()
    return A, b_0[anclas].mean() - A * b_c[anclas].mean()


def enlace_sl(par_c, par_0, anclas=None):
    """Enlace de Stocking-Lord sobre la curva característica de prueba.

    Suave y acotado en (A, B), a diferencia del cociente de medias. Devuelve (nan, nan)
    si el país no se deja enlazar, para que quien llame lo trate explícitamente.
    """
    ncat = par_0["ncat"]
    J = len(par_0["a"] if par_0["fam"] == "grm" else par_0["alpha"])
    if anclas is None or not np.any(anclas):
        anclas = np.ones(J, bool)
    idx = np.where(anclas)[0]
    ks = np.arange(ncat)
    objetivo = sum(curvas(par_0, j) @ ks for j in idx)

    def transformar(j, A, Bc):
        if par_c["fam"] == "grm":
            return probs_grm(par_c["a"][j] / A, A * par_c["b"][j] + Bc, QX, ncat)
        return probs_gpcm(par_c["alpha"][j] / A, A * par_c["beta"][j] + Bc,
                          A * par_c["d"][j], QX, ncat)

    def obj(p):
        A = np.exp(p[0])
        s = sum(transformar(j, A, p[1]) @ ks for j in idx)
        return float(np.sum(QW * (s - objetivo) ** 2))

    r = minimize(obj, np.array([0.0, 0.0]), method="Nelder-Mead",
                 options=dict(xatol=1e-4, fatol=1e-8, maxiter=600))
    A, Bc = float(np.exp(r.x[0])), float(r.x[1])
    return (A, Bc) if (0.1 < A < 10 and abs(Bc) < 5) else (np.nan, np.nan)


# ================================================================ utilidades
def patrones(sub, items, wcol):
    """Colapsa a patrones de respuesta únicos. Devuelve (mat, pesos, códigos)."""
    M = sub[items].to_numpy(dtype=float)
    key = pd.Series([tuple(np.where(np.isnan(r), -1, r).astype(int)) for r in M])
    codes, uniq = pd.factorize(key)
    mat = np.array([[np.nan if v < 0 else float(v) for v in u] for u in uniq])
    w = np.bincount(codes, weights=sub[wcol].to_numpy(), minlength=len(uniq))
    return mat, w, codes


def pend(y, x, w):
    """Pendiente de MCO ponderada de y sobre x, ignorando faltantes."""
    ok = np.isfinite(y) & np.isfinite(x) & np.isfinite(w)
    y, x, w = np.asarray(y)[ok], np.asarray(x)[ok], np.asarray(w)[ok]
    mx = np.average(x, weights=w)
    my = np.average(y, weights=w)
    return float(np.sum(w * (x - mx) * (y - my)) / np.sum(w * (x - mx) ** 2))


def centrar(v, g, w):
    """Resta la media de grupo ponderada, ignorando faltantes."""
    v = np.asarray(v, dtype=float)
    ok = np.isfinite(v) & np.isfinite(w)
    d = pd.DataFrame({"g": np.asarray(g),
                      "vw": np.where(ok, v * w, 0.0),
                      "w": np.where(ok, w, 0.0)})
    s = d.groupby("g")[["vw", "w"]].transform("sum").to_numpy()
    return v - s[:, 0] / np.where(s[:, 1] > 0, s[:, 1], np.nan)


def estandarizar(th, w):
    """Media 0 y desviación 1 ponderadas, que es la métrica del proyecto."""
    mu = np.average(th, weights=w)
    return (th - mu) / np.sqrt(np.average((th - mu) ** 2, weights=w))


def straightliners(crudo, items, invertidos, ncat=5):
    """OECD criterion: same extreme category on every administered item, having been
    administered items of both valences.

    `crudo` must hold the RAW, un-reversed responses (1..ncat). Straightlining is a property
    of the marks on the printed form; applied to reverse-coded responses the rule selects the
    complementary set of students.

    Verified on ST345 over 494,860 students with at least three responses and both valences
    administered: the rule flags 11,934 students, 99.4% of whom have no published STRESAGR
    index in the file.
    """
    extremos = (1, ncat)
    cr = crudo[items].where(crudo[items].isin(range(1, ncat + 1)))
    inv = np.asarray(invertidos)
    pos = [items[j] for j in range(len(items)) if not inv[j]]
    neg = [items[j] for j in range(len(items)) if inv[j]]
    M = cr.to_numpy(dtype=float)
    o = ~np.isnan(M)
    mn = np.nanmin(np.where(o, M, np.inf), axis=1)
    mx = np.nanmax(np.where(o, M, -np.inf), axis=1)
    igual = pd.Series((o.sum(axis=1) >= 1) & (mn == mx) & np.isin(mn, extremos),
                      index=crudo.index)
    return igual & (cr[pos].notna().sum(axis=1) > 0) & (cr[neg].notna().sum(axis=1) > 0)


# ============================================ fiabilidad y consistencia interna
def alfa_pares(X, w=None, min_par=30):
    """Alfa de Cronbach a partir de la matriz de covarianzas POR PARES.

    Within-construct matrix sampling administers 5 of the 10 items to each student, so the
    usual complete-data formula cannot be applied. The pairwise covariance matrix estimates
    the alpha the scale would have if administered in full; restricted to a subset of k items
    it estimates the alpha of a k-item form. This is the quantity to compare against the
    OECD's 0.60 threshold when asking what a half-length scale would have yielded.
    """
    X = np.asarray(X, dtype=float)
    k = X.shape[1]
    if k < 2:
        return np.nan
    if w is None:
        w = np.ones(len(X))
    S = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(i, k):
            m = ~np.isnan(X[:, i]) & ~np.isnan(X[:, j])
            if m.sum() < min_par:
                return np.nan
            ww = w[m]
            xi, xj = X[m, i], X[m, j]
            mi = np.average(xi, weights=ww)
            mj = np.average(xj, weights=ww)
            S[i, j] = S[j, i] = np.sum(ww * (xi - mi) * (xj - mj)) / (ww.sum() - 1)
    tot = S.sum()
    return float(k / (k - 1) * (1 - np.trace(S) / tot)) if tot > 0 else np.nan


def alfa_por_formulario(X, min_items=3, min_n=15):
    """Alfa medio dentro de cada conjunto de ítems efectivamente administrado.

    This reconstructs the quantity reported in Table 19.A.11. Across 611 country-by-language
    groups it agrees with the published values at r = 0.936, median absolute difference
    0.027. Computing alpha over all ten items instead carries a systematic bias of +0.14.
    Averaging is weighted by the number of students per administered item set.
    """
    X = np.asarray(X, dtype=float)
    obs = ~np.isnan(X)
    clave = [tuple(np.where(r)[0]) for r in obs]
    df = pd.DataFrame({"k": clave})
    vals, ns = [], []
    for f, idx in df.groupby("k").groups.items():
        if len(f) < min_items:
            continue
        sub = X[np.asarray(idx)][:, list(f)]
        sub = sub[~np.isnan(sub).any(axis=1)]
        if len(sub) < min_n:
            continue
        kk = sub.shape[1]
        S = np.cov(sub, rowvar=False, ddof=1)
        if S.sum() <= 0:
            continue
        vals.append(kk / (kk - 1) * (1 - np.trace(S) / S.sum()))
        ns.append(len(sub))
    if not vals or sum(ns) < 200:
        return np.nan
    return float(np.average(vals, weights=ns))


def alfa_pares_sb(X, w=None, k_objetivo=5):
    """Alfa de la escala completa proyectado por Spearman-Brown a `k_objetivo` ítems.

    Fallback for `alfa_por_formulario` in small groups: with 637 distinct administered item
    sets in the file, a group of 2,000 students leaves about three per set. It tracks
    Table 19.A.11 less closely (deviations up to 0.10 where alpha is lowest), so report
    which of the two estimators was used.
    """
    a = alfa_pares(X, w)
    if not np.isfinite(a):
        return np.nan
    n = k_objetivo / X.shape[1]
    return float(n * a / (1 + (n - 1) * a))


def fiabilidad_marginal(par, idx=None):
    """Fiabilidad marginal de un formulario con TODOS los ítems de `idx` administrados.

    rho = E_theta[ I(theta) / (1 + I(theta)) ] under an N(0,1) prior, where I is the test
    information. This is the reliability a form would have if administered in full, not the
    reliability obtained under matrix sampling. GRM fits only.
    """
    if idx is None:
        idx = range(len(par["a"]))
    h = 1e-4
    I = np.zeros(len(QX))
    for j in idx:
        a, b, nc = par["a"][j], par["b"][j], par["ncat"]
        P = probs_grm(a, b, QX, nc)
        dP = (probs_grm(a, b, QX + h, nc) - probs_grm(a, b, QX - h, nc)) / (2 * h)
        I += (dP ** 2 / np.clip(P, 1e-9, None)).sum(axis=1)
    return float(np.sum(QW * (I / (1.0 + I))))
