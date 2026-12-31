from __future__ import annotations

import numpy as np
import pandas as pd
import scikit_posthocs as sp
import statsmodels.api as sm
from scipy import stats as st
from scipy.stats.contingency import association
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.contingency_tables import Table
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint


def kappa_with_ci(a, b, n_boot: int = 2000, seed: int = 868, labels=None) -> dict:
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    k = cohen_kappa_score(a, b, labels=labels)
    idx = np.arange(len(a))
    res = st.bootstrap((idx,), lambda i: cohen_kappa_score(a[i], b[i], labels=labels),
                       n_resamples=n_boot, method="percentile", vectorized=False,
                       random_state=np.random.default_rng(seed))
    lo, hi = res.confidence_interval
    return {"kappa": k, "ci_low": lo, "ci_high": hi, "agreement": float((a == b).mean()), "n": len(a)}


def kappa_label(k: float) -> str:
    if np.isnan(k):
        return "n/a"
    for cut, word in [(0, "poor"), (0.2, "slight"), (0.4, "fair"), (0.6, "moderate"),
                      (0.8, "substantial")]:
        if k <= cut:
            return word
    return "almost perfect"


def wilson_ci(count, n, alpha: float = 0.05):
    return proportion_confint(np.asarray(count), np.asarray(n), alpha=alpha, method="wilson")


def chi2_table(ct: pd.DataFrame) -> dict:
    ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
    chi2, p, dof, expected = st.chi2_contingency(ct.values)
    v = association(ct.values, method="cramer")
    return {"chi2": chi2, "dof": dof, "p": p, "cramers_v": v, "n": int(ct.values.sum()),
            "share_cells_expected_lt5": float((expected < 5).mean()), "expected": expected}


def adjusted_residuals(ct: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(Table(ct.values.astype(float)).standardized_resids,
                        index=ct.index, columns=ct.columns)


def cramers_v_label(v: float, dof_min: int) -> str:
    small, medium, large = {1: (.10, .30, .50), 2: (.07, .21, .35)}.get(dof_min, (.06, .17, .29))
    return "large" if v >= large else "medium" if v >= medium else "small" if v >= small else "negligible"


def holm(pvals):
    return multipletests(np.asarray(pvals, float), method="holm")[1]


def kruskal_by_group(df: pd.DataFrame, value: str, group: str, min_n: int = 10) -> dict:
    groups = {k: g[value].dropna().values for k, g in df.groupby(group) if g[value].notna().sum() >= min_n}
    if len(groups) < 2:
        return {"H": np.nan, "p": np.nan, "k": len(groups), "n": 0, "epsilon2": np.nan}
    h, p = st.kruskal(*groups.values())
    n = sum(len(v) for v in groups.values())
    eps2 = (h - len(groups) + 1) / (n - len(groups))      
    return {"H": h, "p": p, "k": len(groups), "n": n, "epsilon2": max(0.0, eps2)}


def dunn_test(df: pd.DataFrame, value: str, group: str, min_n: int = 10) -> pd.DataFrame:
    d = df[[value, group]].dropna()
    keep = d[group].value_counts()
    d = d[d[group].isin(keep[keep >= min_n].index)]
    if d[group].nunique() < 2:
        return pd.DataFrame()
    raw = sp.posthoc_dunn(d, val_col=value, group_col=group)
    adj = sp.posthoc_dunn(d, val_col=value, group_col=group, p_adjust="holm")
    names = list(raw.index)
    rows = [{"group_a": names[i], "group_b": names[j], "p": raw.iloc[i, j], "p_holm": adj.iloc[i, j]}
            for i in range(len(names)) for j in range(i + 1, len(names))]
    return pd.DataFrame(rows)


def signed_log(x):
    """sign(x) * log(1 + |x|). Reddit scores are very skewed and can be negative"""
    x = np.asarray(x, float)
    return np.sign(x) * np.log1p(np.abs(x))


def ols_cluster(y: pd.Series, X: pd.DataFrame, clusters: pd.Series) -> pd.DataFrame:
    Xc = sm.add_constant(X.astype(float), has_constant="add").rename(columns={"const": "Intercept"})
    groups = pd.factorize(clusters)[0]
    res = sm.OLS(np.asarray(y, float), Xc).fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)
    ci = res.conf_int()
    out = pd.DataFrame({"coef": res.params, "se_cluster": res.bse, "t": res.tvalues, "p": res.pvalues,
                        "ci_low": ci[0], "ci_high": ci[1]})
    out.attrs.update({"n": int(res.nobs), "clusters": int(groups.max() + 1), "r2": res.rsquared,
                      "result": res, "columns": list(Xc.columns)})
    return out


def predicted_means(model: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    res = model.attrs["result"]
    ex = sm.add_constant(rows.astype(float), has_constant="add").rename(columns={"const": "Intercept"})
    sf = res.get_prediction(ex[model.attrs["columns"]]).summary_frame(alpha=0.05)
    return pd.DataFrame({"pred": sf["mean"].values, "ci_low": sf["mean_ci_lower"].values,
                         "ci_high": sf["mean_ci_upper"].values}, index=rows.index)


def fmt_p(p: float) -> str:
    if p is None or np.isnan(p):
        return "n/a"
    return "< .001" if p < 0.001 else f"= {p:.3f}".replace("0.", ".")
