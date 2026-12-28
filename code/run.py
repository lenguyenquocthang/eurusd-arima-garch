"""ARIMA and GARCH models for weekly EUR/USD, January 2018 - March 2024.

Usage: python run.py [--data ../data/eurusd_weekly_2018_2024.csv] [--out results]

The mean model is a subset ARIMA(19,1,1): a constant, AR lag 19 and MA lag 1 on the first difference.
Differences are expressed in US cents (100 x USD per EUR) so that coefficients and variances are well scaled.
"""
from __future__ import annotations

import os
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from arch.bootstrap import MCS
from arch.unitroot import KPSS
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, pacf

N_TEST = 104        # out-of-sample weeks
AR_LAG = 19
SEED = 2024


def load(path: str) -> pd.Series:
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. The price data are not distributed: see data/README.md")
    s = pd.read_csv(path, parse_dates=["date"]).set_index("date")["eurusd"].sort_index()
    if s.isna().any() or (s <= 0).any() or s.index.has_duplicates:
        raise ValueError("prices must be positive, complete and unique by date")
    if (s.index.to_series().diff().dropna().dt.days != 7).any():
        raise ValueError("weekly dates must be consecutive")
    return s


# ---------------------------------------------------------------- joint ARMA-GARCH by maximum likelihood
class ArmaGarch:
    """dy_t = c + phi dy_{t-19} + u_t + theta u_{t-1};  h_t = omega + sum a_i u2_{t-i} + sum b_j h_{t-j} (+ gamma u2 I[u<0])."""

    def __init__(self, dy: np.ndarray, p: int = 1, q: int = 1, dist: str = "normal", gjr: bool = False, mean: bool = True):
        self.dy, self.q, self.p, self.dist, self.gjr, self.mean = np.asarray(dy, float), q, p, dist, gjr, mean

    def _unpack(self, x):
        k = 3 if self.mean else 0
        m = x[:3] if self.mean else (0.0, 0.0, 0.0)
        om, a, b = x[k], x[k + 1:k + 1 + self.q], x[k + 1 + self.q:k + 1 + self.q + self.p]
        i = k + 1 + self.q + self.p
        g = x[i] if self.gjr else 0.0
        nu = x[-1] if self.dist == "t" else None
        return m, om, a, b, g, nu

    def filter(self, x, dy=None):
        """Residuals u_t (from t = 19) and conditional variances h_t, plus the one-step-ahead forecasts."""
        dy = self.dy if dy is None else dy
        (c, phi, th), om, a, b, g, _ = self._unpack(x)
        e = dy[AR_LAG:] - c - phi * dy[:-AR_LAG]
        u = lfilter([1.0], [1.0, th], e)
        s2 = u.var()
        drive = np.full(len(u) + 1, om)
        for i, ai in enumerate(a, 1):
            pad = np.concatenate([np.full(i, s2), u ** 2])[:len(u) + 1]
            drive += ai * pad
        if self.gjr:
            drive += g * np.concatenate([[s2 / 2], u ** 2 * (u < 0)])
        if len(b):
            den = np.concatenate([[1.0], -np.asarray(b)])
            zi = np.array([sum(b[j] * s2 for j in range(i, len(b))) for i in range(len(b))])
            h, _ = lfilter([1.0], den, drive, zi=zi)
        else:
            h = drive
        mu_next = c + phi * dy[-AR_LAG] + th * u[-1]
        return u, h[:-1], mu_next, h[-1]

    def nll(self, x):
        _, om, a, b, g, nu = self._unpack(x)
        if om <= 0 or min([*a, *b, 0]) < 0 or a[0] + g < 0 or sum(a) + sum(b) + g / 2 >= .9999 or (self.mean and abs(x[2]) >= .999) or (nu is not None and not 2.05 < nu < 200):
            return 1e10
        u, h, *_ = self.filter(x)
        if h.min() <= 0 or not np.isfinite(h).all():
            return 1e10
        if nu is None:
            return 0.5 * np.sum(np.log(2 * np.pi * h) + u ** 2 / h)
        return -np.sum(stats.t.logpdf(u * np.sqrt(nu / (nu - 2) / h), nu) + 0.5 * np.log(nu / (nu - 2) / h))

    def fit(self, start=None):
        v = self.dy.var(); m0 = [self.dy.mean(), .1, -.15] if self.mean else []
        starts = [start] if start is not None else []
        for sa, sb in ((.09, .83), (.15, .6), (.05, .92)):
            a = [sa / self.q] * self.q; b = [sb / max(self.p, 1)] * self.p
            rest = 1 - sa - (sb if self.p else 0) - (.02 if self.gjr else 0)
            starts.append([*m0, v * rest, *a, *b, *([.04] if self.gjr else []), *([8.0] if self.dist == "t" else [])])
        best = None
        for x0 in starts:
            r = minimize(self.nll, x0, method="Nelder-Mead", options={"maxiter": 6000, "maxfev": 6000, "xatol": 1e-7, "fatol": 1e-8, "adaptive": True})
            if best is None or r.fun < best.fun - 1e-7:
                best = r
            if start is not None and r.fun < 1e9:
                break
        self.x, self.ll, self.n = best.x, -best.fun, len(self.dy) - AR_LAG
        return self

    def std_errors(self):
        """Inverse-Hessian standard errors; ARCH/GARCH coefficients estimated at the zero bound are held fixed (NaN)."""
        k0 = 3 if self.mean else 0
        free = [i for i in range(len(self.x)) if not (k0 < i <= k0 + self.q + self.p and self.x[i] < 1e-4)]
        k = len(free); H = np.empty((k, k)); d = np.maximum(np.abs(self.x) * 1e-3, 1e-5); f = self.nll; I = np.eye(len(self.x))
        for r in range(k):
            for c in range(r, k):
                ei, ej = I[free[r]] * d[free[r]], I[free[c]] * d[free[c]]
                H[r, c] = H[c, r] = (f(self.x + ei + ej) - f(self.x + ei - ej) - f(self.x - ei + ej) + f(self.x - ei - ej)) / (4 * d[free[r]] * d[free[c]])
        se = np.full(len(self.x), np.nan)
        with np.errstate(invalid="ignore"):
            se[free] = np.sqrt(np.diag(np.linalg.inv(H)))
        return se

    def summary(self, names):
        se = self.std_errors(); k = len(self.x)
        return {"coef": dict(zip(names, self.x)), "se": dict(zip(names, se)), "p": dict(zip(names, 2 * stats.norm.sf(abs(self.x / se)))),
                "ll": self.ll, "aic": -2 * self.ll + 2 * k, "sic": -2 * self.ll + k * np.log(self.n), "k": k, "n": self.n}


# ---------------------------------------------------------------- tests
def dm_test(d: np.ndarray) -> dict:
    """One-step Diebold-Mariano test with the Harvey-Leybourne-Newbold correction."""
    n = len(d); t = d.mean() / (d.std(ddof=0) / np.sqrt(n)) * np.sqrt((n - 1) / n)
    return {"t": t, "p": 2 * stats.t.sf(abs(t), n - 1)}


def clark_west(e_small, e_big, f_small, f_big) -> dict:
    """Clark-West (2007) test for nested models; one-sided p-value, H1: the larger model forecasts better."""
    f = e_small ** 2 - (e_big ** 2 - (f_small - f_big) ** 2)
    t = f.mean() / (f.std(ddof=1) / np.sqrt(len(f)))
    return {"t": t, "p": stats.norm.sf(t)}


def _ll(x, n, p):
    return (x * np.log(p) if x else 0.0) + ((n - x) * np.log(1 - p) if n > x else 0.0)


def coverage(viol: np.ndarray, p: float) -> dict:
    n, x = len(viol), int(viol.sum())
    lu = -2 * (_ll(x, n, p) - (_ll(x, n, x / n) if 0 < x < n else 0))
    a, b = viol[:-1], viol[1:]
    n01, n11 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 1)).sum())
    n0, n1 = int((a == 0).sum()), int((a == 1).sum()); pi = (n01 + n11) / (n - 1)
    li = max(-2 * (_ll(n01 + n11, n - 1, pi) - _ll(n01, n0, n01 / max(n0, 1)) - (_ll(n11, n1, n11 / n1) if n1 else 0)), 0) if x else 0.0
    return {"x": x, "n": n, "expected": n * p, "p_uc": stats.chi2.sf(lu, 1), "p_ind": stats.chi2.sf(li, 1), "p_cc": stats.chi2.sf(lu + li, 2)}


# ---------------------------------------------------------------- main
def arima_fit(dy, p, q):
    order = (p if p < 2 else [p], 0, q if q < 2 else [q])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(dy, order=order, trend="c").fit()


def main(data: str, out: str) -> None:
    s = load(data); y = s.to_numpy(); dy = 100 * np.diff(y); n = len(dy); res: dict = {}
    res["desc"] = {"n": len(y), "mean": y.mean(), "sd": y.std(ddof=1), "min": y.min(), "min_date": str(s.idxmin().date()), "max": y.max(), "max_date": str(s.idxmax().date()),
                   "skew": stats.skew(y), "kurt": stats.kurtosis(y) + 3,
                   "dy": {"mean": dy.mean(), "sd": dy.std(ddof=1), "skew": stats.skew(dy), "exkurt": stats.kurtosis(dy), "jb_p": stats.jarque_bera(dy).pvalue},
                   "sd_by_year": {str(k): v for k, v in pd.Series(dy, s.index[1:]).groupby(s.index[1:].year).std().items()}}
    ut = {}
    for nm, x in (("level", y), ("diff", dy)):
        ut[nm] = {"adf_c": adfuller(x, regression="c", autolag="BIC", result_object=False)[:2], "adf_ct": adfuller(x, regression="ct", autolag="BIC", result_object=False)[:2]}
        k = KPSS(x, trend="c"); ut[nm]["kpss"] = [float(k.stat), float(k.pvalue)]
    res["unit_root"] = ut
    res["acf"] = {"acf": acf(dy, nlags=20)[1:], "pacf": pacf(dy, nlags=20)[1:], "band": 1.96 / np.sqrt(n), "lb20_p": acorr_ljungbox(dy, [10, 20]).lb_pvalue.tolist()}

    cand = {}
    for p in (1, 19):
        for q in (1, 8, 17):
            f = arima_fit(dy, p, q); cand[f"ARIMA({p},1,{q})"] = {"aic": f.aic, "sic": f.bic, "ll": f.llf}
    for nm, order in (("random walk with drift", (0, 0, 0)), ("ARIMA(0,1,1)", (0, 0, 1)), ("ARIMA(1,1,0)", (1, 0, 0))):
        f = ARIMA(dy, order=order, trend="c").fit(); cand[nm] = {"aic": f.aic, "sic": f.bic, "ll": f.llf}
    f0 = ARIMA(dy, order=(0, 0, 0), trend="n").fit(); cand["random walk"] = {"aic": f0.aic, "sic": f0.bic, "ll": f0.llf}
    res["candidates"] = cand
    f = arima_fit(dy, 19, 1); nm = ["const", "ar19", "ma1", "sigma2"]
    e = f.resid[AR_LAG:]
    res["arima"] = {"coef": dict(zip(nm, f.params)), "se": dict(zip(nm, f.bse)), "p": dict(zip(nm, f.pvalues)), "aic": f.aic, "sic": f.bic,
                    "adj_r2": 1 - (f.resid ** 2).sum() / (n - 3) / dy.var(ddof=1),
                    "resid": {"lb_p": acorr_ljungbox(e, [10, 20], model_df=2).lb_pvalue.tolist(), "kurt": stats.kurtosis(e) + 3, "jb_p": stats.jarque_bera(e).pvalue,
                              "arch_lm_p": [het_arch(e, nlags=k, result_object=False)[1] for k in range(1, 6)]}}
    # variance models (all condition on the first 19 differences)
    vm = {"ARCH(2)": (0, 2, "normal", False), "GARCH(1,1)": (1, 1, "normal", False), "GARCH(1,2)": (1, 2, "normal", False), "GARCH(2,1)": (2, 1, "normal", False),
          "GARCH(2,2)": (2, 2, "normal", False), "GARCH(1,1)-t": (1, 1, "t", False), "GJR-GARCH(1,1)-t": (1, 1, "t", True)}
    res["variance_models"] = {}; fits = {}
    for name, (p, q, dist, gjr) in vm.items():
        m = ArmaGarch(dy, p, q, dist, gjr).fit(); fits[name] = m
        names = ["const", "ar19", "ma1", "omega", *[f"alpha{i + 1}" for i in range(q)], *[f"beta{i + 1}" for i in range(p)], *(["gamma"] if gjr else []), *(["nu"] if dist == "t" else [])]
        res["variance_models"][name] = m.summary(names)
    c0 = ArmaGarch(dy); nll0 = lambda x: .5 * np.sum(np.log(2 * np.pi * x[3]) + lfilter([1.], [1., x[2]], dy[19:] - x[0] - x[1] * dy[:-19]) ** 2 / x[3]) if x[3] > 0 and abs(x[2]) < 1 else 1e10
    r0 = minimize(nll0, [0, .1, -.15, dy.var()], method="Nelder-Mead", options={"maxiter": 5000, "xatol": 1e-7, "fatol": 1e-8})
    res["variance_models"]["constant variance"] = {"ll": -r0.fun, "aic": 2 * r0.fun + 8, "sic": 2 * r0.fun + 4 * np.log(n - 19), "k": 4, "n": n - 19}
    g = fits["GARCH(1,1)"]; om, a, b = g.x[3:6]; u, h, mu1, h1 = g.filter(g.x); z = u / np.sqrt(h)
    res["garch"] = {"persistence": a + b, "half_life": np.log(.5) / np.log(a + b), "sd_uncond": np.sqrt(om / (1 - a - b)),
                    "z": {"kurt": stats.kurtosis(z) + 3, "lb2_p": acorr_ljungbox(z ** 2, [10]).lb_pvalue.iloc[0], "arch_lm5_p": het_arch(z, nlags=5, result_object=False)[1]}}

    # ------------------------------------------------ out of sample, expanding window, re-estimated every week
    T0 = n - N_TEST; K = {k: np.empty(N_TEST) for k in ("arima", "garch", "garch_t", "arma_sic", "drift")}
    V = {k: np.empty(N_TEST) for k in ("constant", "ewma", "garch", "garch_t", "gjr_t")}; NU = np.empty(N_TEST); NUg = np.empty(N_TEST); picks = []
    xg = xt = xj = None; ew = dy[:20].var()
    for t in range(1, T0): ew = .94 * ew + .06 * dy[t - 1] ** 2
    for i in range(N_TEST):
        w = dy[:T0 + i]
        K["drift"][i] = w.mean(); K["arima"][i] = float(arima_fit(w, 19, 1).forecast(1)[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lowfits = [(ARIMA(w, order=(p, 0, q), trend=tr).fit(), (p, q, tr)) for p, q, tr in ((0, 0, "n"), (0, 0, "c"), (1, 0, "n"), (0, 1, "n"), (1, 1, "n"))]
        bf = min(lowfits, key=lambda f: f[0].bic); picks.append(str(bf[1])); K["arma_sic"][i] = float(bf[0].forecast(1)[0])
        m = ArmaGarch(w).fit(xg); xg = m.x; _, _, K["garch"][i], V["garch"][i] = m.filter(m.x)
        m = ArmaGarch(w, dist="t").fit(xt); xt = m.x; _, _, K["garch_t"][i], V["garch_t"][i] = m.filter(m.x); NU[i] = m.x[-1]
        m = ArmaGarch(w, dist="t", gjr=True).fit(xj); xj = m.x; _, _, _, V["gjr_t"][i] = m.filter(m.x); NUg[i] = m.x[-1]
        ew = .94 * ew + .06 * w[-1] ** 2; V["ewma"][i] = ew
        V["constant"][i] = w.var(ddof=1)
    act = dy[T0:]; E = {"random_walk": act, **{k: act - v for k, v in K.items()}}
    prev = 100 * y[T0:-1]
    oos = {"start": str(s.index[T0 + 1].date()), "end": str(s.index[-1].date()), "n": N_TEST, "sic_picks": pd.Series(picks).value_counts().to_dict(), "models": {}}
    for k, er in E.items():
        d = {"rmse": np.sqrt((er ** 2).mean()), "mae": abs(er).mean(), "mape": 100 * (abs(er) / (prev + act)).mean()}
        if k != "random_walk":
            ok = int((np.sign(K[k]) == np.sign(act))[(act != 0) & (K[k] != 0)].sum()); m = int(((act != 0) & (K[k] != 0)).sum())
            d |= {"theil_u": d["rmse"] / np.sqrt((act ** 2).mean()), "hit": ok / m if m else None, "hit_n": m, "hit_p": stats.binomtest(ok, m).pvalue if m else None}
            if np.abs(K[k]).max() > 0:
                d |= {"dm": dm_test(er ** 2 - act ** 2), "cw": clark_west(act, er, np.zeros(N_TEST), K[k])}
        oos["models"][k] = d
    oos["dm_garch_vs_arima"] = dm_test(E["garch"] ** 2 - E["arima"] ** 2)
    # variance forecasts: QLIKE against squared error of the no-change forecast
    r2 = act ** 2; Q = {k: np.log(v) + r2 / v for k, v in V.items()}
    vol = {k: {"qlike": q.mean(), "mse": ((r2 - V[k]) ** 2).mean()} for k, q in Q.items()}
    for k in Q:
        if k != "constant": vol[k]["dm_vs_constant"] = dm_test(Q[k] - Q["constant"])
    mcs = MCS(pd.DataFrame(Q), size=.10, reps=10_000, block_size=8, seed=SEED); mcs.compute()
    for k, p in mcs.pvalues["Pvalue"].items(): vol[k]["mcs_p"] = p
    oos["volatility"] = vol; oos["mcs_included"] = list(mcs.included)
    # value at risk for a long EUR position (loss when EUR/USD falls) and a short one, mean forecast set to zero
    qn = lambda c: stats.norm.ppf(c); qt = lambda c, nu: stats.t.ppf(c, nu) * np.sqrt((nu - 2) / nu)
    var = {}
    for c in (.95, .99):
        bands = {"constant": qn(c) * np.sqrt(V["constant"]), "ewma": qn(c) * np.sqrt(V["ewma"]), "garch": qn(c) * np.sqrt(V["garch"]), "garch_t": qt(c, NU) * np.sqrt(V["garch_t"]), "gjr_t": qt(c, NUg) * np.sqrt(V["gjr_t"])}
        var[str(c)] = {k: {"long": coverage((act < -b).astype(int), 1 - c), "short": coverage((act > b).astype(int), 1 - c), "width": b.mean()} for k, b in bands.items()}
    oos["var"] = var; oos["nu"] = [NU.min(), NU.max()]
    oos["series"] = {"date": [str(d.date()) for d in s.index[T0 + 1:]], "actual": y[T0 + 1:], "arima": (prev + K["arima"]) / 100, "garch": (prev + K["garch"]) / 100, "sigma_garch": np.sqrt(V["garch"]), "sigma_garch_t": np.sqrt(V["garch_t"]), "dy": act}
    res["oos"] = oos
    # one-step forecast for the week after the sample
    res["next"] = {"arima": (100 * y[-1] + float(f.forecast(1)[0])) / 100, "garch": (100 * y[-1] + mu1) / 100, "sd_cents": np.sqrt(h1)}
    # robustness: log returns instead of differences
    lr = 100 * np.diff(np.log(y)); fl = arima_fit(lr, 19, 1); ml = ArmaGarch(lr).fit()
    res["log_returns"] = {"ar19": [fl.params[1], fl.pvalues[1]], "ma1": [fl.params[2], fl.pvalues[2]], "alpha": ml.x[4], "beta": ml.x[5], "persistence": ml.x[4] + ml.x[5]}

    def conv(o):
        if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple, np.ndarray)): return [conv(v) for v in o]
        if isinstance(o, (float, np.floating)): return None if np.isnan(o) else round(float(o), 6)
        return int(o) if isinstance(o, np.integer) else o

    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, "arima_garch_results.json").write_text(json.dumps(conv(res), indent=1), encoding="utf-8")
    print("written", Path(out, "arima_garch_results.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="../data/eurusd_weekly_2018_2024.csv"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); main(a.data, a.out)
