"""
Comparing Claude's labels with mine (RQ3). Kept in one module so notebooks 02, 03
and 05 compute agreement the same way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from .stats import kappa_with_ci, kappa_label


def merge_human_llm(items: pd.DataFrame, human: pd.DataFrame, llm: pd.DataFrame) -> pd.DataFrame:
    """One row per item with my labels (*_human), Claude's (*_llm) and match flags.

    Items Claude hasn't labeled yet are dropped, with a printed count.
    """
    h = human.rename(columns={c: f"{c}_human" for c in human.columns if c != "item_id"})
    l = llm.rename(columns={"comment_id": "id"})
    keep = ["id", "primary_type", "secondary_type", "stance", "sarcasm", "confidence", "rationale"]
    l = l[[c for c in keep if c in l.columns]]
    l = l.rename(columns={c: f"{c}_llm" for c in l.columns if c not in ("id", "rationale")})
    m = items.merge(h, on="item_id", how="inner").merge(l, on="id", how="left")
    missing = m["primary_type_llm"].isna().sum()
    if missing:
        print(f"note: {missing} item(s) have no LLM label yet and are left out of the metrics.")
    m = m[m["primary_type_llm"].notna()].copy()
    m["primary_match"] = m["primary_type_human"] == m["primary_type_llm"]
    m["stance_match"] = m["stance_human"] == m["stance_llm"]
    # Lenient match: two equally strong arguments can reasonably be ranked either way round,
    # so a swap between primary and secondary counts as agreement here.
    m["primary_match_lenient"] = m["primary_match"] | \
        (m["primary_type_llm"] == m["secondary_type_human"]) | \
        (m["primary_type_human"] == m["secondary_type_llm"])
    m["primary_error"] = ~m["primary_match"]
    return m.reset_index(drop=True)


def agreement_summary(m: pd.DataFrame, cfg) -> pd.DataFrame:
    """Agreement, Cohen's kappa with bootstrap CI and macro F1, one row per measure."""
    rows = []
    for label, a, b, labels in [
        ("Primary argument type", "primary_type_human", "primary_type_llm", cfg.ARG_TYPES),
        ("Stance", "stance_human", "stance_llm", cfg.STANCES),
        ("Sarcasm flag", "sarcasm_human", "sarcasm_llm", cfg.YES_NO),
    ]:
        if a not in m or b not in m:
            continue
        k = kappa_with_ci(m[a], m[b], labels=labels)
        f1 = f1_score(m[a], m[b], labels=[x for x in labels if x in set(m[a]) | set(m[b])],
                      average="macro", zero_division=0)
        rows.append({"measure": label, "n": k["n"], "percent_agreement": 100 * k["agreement"],
                     "cohen_kappa": k["kappa"], "kappa_ci_low": k["ci_low"],
                     "kappa_ci_high": k["ci_high"], "interpretation": kappa_label(k["kappa"]),
                     "macro_f1": f1})
    rows.append({"measure": "Primary type (lenient: matches primary or secondary)", "n": len(m),
                 "percent_agreement": 100 * m["primary_match_lenient"].mean()})
    return pd.DataFrame(rows)


def per_class_report(m: pd.DataFrame, cfg) -> pd.DataFrame:
    labels = [c for c in cfg.ARG_TYPES if c in set(m["primary_type_human"]) | set(m["primary_type_llm"])]
    rep = classification_report(m["primary_type_human"], m["primary_type_llm"], labels=labels,
                                output_dict=True, zero_division=0)
    df = pd.DataFrame(rep).T.loc[labels, ["precision", "recall", "f1-score", "support"]]
    df["support"] = df["support"].astype(int)
    df["llm_predicted_n"] = m["primary_type_llm"].value_counts().reindex(labels).fillna(0).astype(int)
    return df.round(3)


def confusion(m: pd.DataFrame, labels, a="primary_type_human", b="primary_type_llm",
              normalize: bool = False) -> pd.DataFrame:
    cm = confusion_matrix(m[a], m[b], labels=labels)
    df = pd.DataFrame(cm, index=[f"H:{l}" for l in labels], columns=[f"L:{l}" for l in labels])
    if normalize:
        df = 100 * df.div(df.sum(axis=1).replace(0, np.nan), axis=0)
    return df


def kappa_by_group(m: pd.DataFrame, group: str, cfg) -> pd.DataFrame:
    rows = []
    for g, d in m.groupby(group):
        kp = kappa_with_ci(d["primary_type_human"], d["primary_type_llm"], labels=cfg.ARG_TYPES, n_boot=1000)
        ks = kappa_with_ci(d["stance_human"], d["stance_llm"], labels=cfg.STANCES, n_boot=1000)
        rows.append({group: g, "n": len(d),
                     "primary_kappa": kp["kappa"], "primary_ci": f"[{kp['ci_low']:.2f}, {kp['ci_high']:.2f}]",
                     "primary_error_rate_%": 100 * (1 - kp["agreement"]),
                     "stance_kappa": ks["kappa"], "stance_error_rate_%": 100 * (1 - ks["agreement"])})
    return pd.DataFrame(rows)


def error_rate_by(m: pd.DataFrame, factor: str, error_col: str = "primary_error") -> tuple[pd.DataFrame, dict]:
    """Error rate per level of a factor, plus a test: Fisher's exact for two levels
    (cells are small), chi-square otherwise."""
    t = m.groupby(factor, observed=True)[error_col].agg(["sum", "size"])
    t.columns = ["errors", "n"]
    t["error_rate_%"] = 100 * t["errors"] / t["n"]
    ct = np.column_stack([t["errors"], t["n"] - t["errors"]])
    test = {"factor": factor}
    if ct.shape[0] == 2:
        _, p = st.fisher_exact(ct)
        test.update({"test": "Fisher exact", "p": p})
    elif ct.shape[0] > 2 and (ct.sum(axis=0) > 0).all():
        chi2, p, dof, _ = st.chi2_contingency(ct)
        test.update({"test": f"chi-square (df={dof})", "p": p, "chi2": chi2})
    else:
        test.update({"test": "n/a", "p": np.nan})
    return t.reset_index(), test
