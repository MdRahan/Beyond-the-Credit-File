"""Part 2 (Paper 3): Calibration-Aware APR Pricing, Thin-File Ablation & Fairness Across 2 Countries."""

from __future__ import annotations

from pathlib import Path
import re
import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_SEED = 42

# Late-2026 Bangladesh Break-Even Pricing Parameters
R0_BASE = 0.115       # 11.5% funding + digital servicing floor
LGD_UNSECURED = 0.70  # 70% Loss Given Default for unsecured micro/SME loans
MRA_APR_CAP = 0.24    # 24.0% statutory MRA microfinance cap

HC_CONVENTIONAL_COLS = [
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "AMT_REQ_CREDIT_BUREAU_HOUR", "AMT_REQ_CREDIT_BUREAU_DAY",
    "AMT_REQ_CREDIT_BUREAU_WEEK", "AMT_REQ_CREDIT_BUREAU_MON",
    "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_REQ_CREDIT_BUREAU_YEAR",
]

HC_NON_BUREAU_COLS = [
    "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "AMT_INCOME_TOTAL",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_EMPLOYED_ANOM",
    "DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE",
    "CNT_CHILDREN", "CNT_FAM_MEMBERS", "REGION_RATING_CLIENT_W_CITY",
    "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE",
    "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_EMAIL",
    "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "CODE_GENDER",
]


def sanitize_names(names: list[str]) -> list[str]:
    cleaned, seen = [], {}
    for name in names:
        safe = re.sub(r"[\[\]<>,:\"{}\s]+", "_", str(name)).strip("_")
        if safe in seen:
            seen[safe] += 1
            safe = f"{safe}_{seen[safe]}"
        else:
            seen[safe] = 0
        cleaned.append(safe)
    return cleaned


def breakeven_apr(p_hat: np.ndarray, r0: float = R0_BASE, lgd: float = LGD_UNSECURED) -> np.ndarray:
    """Zero-expected-profit APR: r(p) = (r0 + p * LGD) / (1 - p), capped at 200% for numerical stability."""
    p_clip = np.clip(p_hat, 0.0, 0.90)
    return np.minimum((r0 + p_clip * lgd) / (1.0 - p_clip), 2.0)


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def calibrate_probabilities(
    va_raw: np.ndarray, y_val: np.ndarray, te_raw: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit Platt (sigmoid) and Isotonic calibration strictly on the validation split."""
    eps = 1e-6
    va_logit = np.log(np.clip(va_raw, eps, 1 - eps) / (1 - np.clip(va_raw, eps, 1 - eps))).reshape(-1, 1)
    te_logit = np.log(np.clip(te_raw, eps, 1 - eps) / (1 - np.clip(te_raw, eps, 1 - eps))).reshape(-1, 1)

    platt = LogisticRegression(solver="lbfgs")
    platt.fit(va_logit, y_val)
    va_platt = platt.predict_proba(va_logit)[:, 1]
    te_platt = platt.predict_proba(te_logit)[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(va_raw, y_val)
    va_iso = iso.predict(va_raw)
    te_iso = iso.predict(te_raw)
    return va_platt, te_platt, va_iso, te_iso


def tune_f1_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    p, r, t = precision_recall_curve(y_val, val_probs)
    if len(t) == 0:
        return 0.5
    f1 = (2 * p[:-1] * r[:-1]) / (p[:-1] + r[:-1] + 1e-12)
    return float(np.clip(t[int(np.argmax(f1))], 0.01, 0.99))


def paired_bootstrap_auc_pvalue(
    y_true: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray, n_boot: int = 300
) -> tuple[float, float]:
    obs_diff = float(roc_auc_score(y_true, probs_a) - roc_auc_score(y_true, probs_b))
    rng = np.random.default_rng(RANDOM_SEED)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(float(roc_auc_score(yb, probs_a[idx]) - roc_auc_score(yb, probs_b[idx])))
    arr = np.array(diffs)
    p_val = float(2 * min(np.mean(arr <= 0), np.mean(arr >= 0)))
    return obs_diff, min(p_val, 1.0)


def fit_transform_tabular(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    cols: list[str],
    scale_numeric: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cols = [c for c in cols if c in X_tr.columns]
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(X_tr[c])]
    cat_cols = [c for c in cols if c not in num_cols]

    meds = {c: (float(m) if not np.isnan(m := X_tr[c].median()) else 0.0) for c in num_cols}

    def _clean(df_in: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        n_df = pd.DataFrame(index=df_in.index)
        for c in num_cols:
            n_df[c] = df_in[c].replace([np.inf, -np.inf], np.nan).fillna(meds[c]).astype(np.float32)
        c_df = pd.DataFrame(index=df_in.index)
        for c in cat_cols:
            c_df[c] = df_in[c].fillna("Unknown").astype(str)
        return n_df, c_df

    tr_n, tr_c = _clean(X_tr)
    va_n, va_c = _clean(X_va)
    te_n, te_c = _clean(X_te)

    if scale_numeric and num_cols:
        scaler = StandardScaler()
        tr_n = pd.DataFrame(scaler.fit_transform(tr_n), columns=num_cols, index=tr_n.index)
        va_n = pd.DataFrame(scaler.transform(va_n), columns=num_cols, index=va_n.index)
        te_n = pd.DataFrame(scaler.transform(te_n), columns=num_cols, index=te_n.index)

    if cat_cols:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        tr_ohe = ohe.fit_transform(tr_c)
        va_ohe = ohe.transform(va_c)
        te_ohe = ohe.transform(te_c)
        names = list(ohe.get_feature_names_out(cat_cols))
        tr_out = pd.concat([tr_n, pd.DataFrame(tr_ohe, columns=names, index=tr_n.index)], axis=1)
        va_out = pd.concat([va_n, pd.DataFrame(va_ohe, columns=names, index=va_n.index)], axis=1)
        te_out = pd.concat([te_n, pd.DataFrame(te_ohe, columns=names, index=te_n.index)], axis=1)
    else:
        tr_out, va_out, te_out = tr_n, va_n, te_n

    safe = sanitize_names(list(tr_out.columns))
    tr_out.columns = safe
    va_out.columns = safe
    te_out.columns = safe
    return tr_out.astype(np.float32), va_out.astype(np.float32), te_out.astype(np.float32)


def make_models(spw: float) -> list[tuple[str, object, bool]]:
    return [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=500, class_weight="balanced", solver="lbfgs"),
            True,
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=16,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "XGBoost (Weighted)",
            XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=spw,
                tree_method="hist",
                eval_metric="auc",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "LightGBM (Weighted)",
            lgb.LGBMClassifier(
                n_estimators=300,
                max_depth=5,
                num_leaves=31,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=spw,
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbose=-1,
            ),
            False,
        ),
    ]


def evaluate_calibration_and_apr(
    dataset_label: str,
    model_name: str,
    y_val: np.ndarray,
    y_test: np.ndarray,
    va_raw: np.ndarray,
    te_raw: np.ndarray,
    thin_mask: np.ndarray | None = None,
) -> tuple[list[dict], dict]:
    """Compare Raw vs Platt vs Isotonic probabilities on calibration + Bangladesh break-even APR rationing."""
    va_platt, te_platt, va_iso, te_iso = calibrate_probabilities(va_raw, y_val, te_raw)
    good_mask = y_test == 0
    base_true_apr = float(breakeven_apr(np.array([y_test.mean()]))[0] * 100.0)
    iso_apr_good = breakeven_apr(te_iso[good_mask]) * 100.0

    rows = []
    for cal_name, va_p, te_p in (
        ("Raw", va_raw, te_raw),
        ("Platt", va_platt, te_platt),
        ("Isotonic", va_iso, te_iso),
    ):
        auc = float(roc_auc_score(y_test, te_p))
        pr_auc = float(average_precision_score(y_test, te_p))
        brier = float(brier_score_loss(y_test, te_p))
        ece = expected_calibration_error(y_test, te_p)

        thresh = tune_f1_threshold(y_val, va_p)
        preds = (te_p >= thresh).astype(int)
        bal_acc = float(balanced_accuracy_score(y_test, preds))
        _, _, f1, _ = precision_recall_fscore_support(y_test, preds, labels=[1], zero_division=0)

        apr_all = breakeven_apr(te_p) * 100.0
        apr_good = apr_all[good_mask]
        rationed_good_pct = float((apr_good > MRA_APR_CAP * 100.0).mean() * 100.0)
        mean_overcharge_pp = float((apr_good - iso_apr_good).mean())

        row = {
            "Dataset": dataset_label,
            "Model": model_name,
            "Calibration": cal_name,
            "ROC_AUC": round(auc, 4),
            "PR_AUC": round(pr_auc, 4),
            "Brier": round(brier, 4),
            "ECE": round(ece, 4),
            "Bal_Acc": round(bal_acc, 4),
            "Def_F1": round(float(f1[0]), 4),
            "Mean_Good_APR_%": round(float(apr_good.mean()), 2),
            "Mean_APR_Overcharge_pp": round(mean_overcharge_pp, 2),
            "Good_Rationed_Over24%": round(rationed_good_pct, 2),
        }
        if thin_mask is not None:
            thin_good = thin_mask & good_mask
            row["ThinGood_Rationed_Over24%"] = round(
                float((apr_all[thin_good] > MRA_APR_CAP * 100.0).mean() * 100.0), 2
            )
        rows.append(row)

    return rows, {
        "va_platt": va_platt,
        "te_platt": te_platt,
        "va_iso": va_iso,
        "te_iso": te_iso,
        "te_raw": te_raw,
        "base_true_apr": base_true_apr,
    }


def compute_fairness_and_apr_gaps(
    dataset_label: str,
    variant: str,
    y_test: np.ndarray,
    probs: np.ndarray,
    thresh: float,
    groups: np.ndarray,
    attr_name: str,
) -> tuple[list[dict], dict]:
    preds_def = (probs >= thresh).astype(int)
    apr = breakeven_apr(probs) * 100.0
    rows, stats = [], {}
    for g in sorted(np.unique(groups)):
        m = groups == g
        if m.sum() < 50:
            continue
        yt, pd_hat, ap = y_test[m], preds_def[m], apr[m]
        good = yt == 0
        bad = yt == 1
        app_rate = float((pd_hat == 0).mean())
        frr_good = float(pd_hat[good].mean())
        tpr_bad = float(pd_hat[bad].mean()) if bad.sum() > 0 else np.nan
        mean_good_apr = float(ap[good].mean())
        rationed_good = float((ap[good] > MRA_APR_CAP * 100.0).mean() * 100.0)
        stats[str(g)] = {
            "app": app_rate,
            "frr": frr_good,
            "tpr": tpr_bad,
            "apr": mean_good_apr,
            "rat": rationed_good,
        }
        rows.append(
            {
                "Dataset": dataset_label,
                "Variant": variant,
                "Attribute": attr_name,
                "Group": str(g),
                "N_Test": int(m.sum()),
                "True_Default_%": round(float(yt.mean() * 100), 2),
                "Approval_Rate": round(app_rate, 4),
                "Good_FRR": round(frr_good, 4),
                "Default_TPR": round(tpr_bad, 4),
                "Mean_Good_APR_%": round(mean_good_apr, 2),
                "Good_Rationed_Over24%": round(rationed_good, 2),
            }
        )
    gap = {"Dataset": dataset_label, "Variant": variant, "Attribute": attr_name}
    if len(stats) >= 2:
        gap.update(
            {
                "DP_Diff": round(
                    max(v["app"] for v in stats.values()) - min(v["app"] for v in stats.values()), 4
                ),
                "Good_FRR_Gap": round(
                    max(v["frr"] for v in stats.values()) - min(v["frr"] for v in stats.values()), 4
                ),
                "EO_Diff": round(
                    max(v["tpr"] for v in stats.values()) - min(v["tpr"] for v in stats.values()), 4
                ),
                "Good_APR_Gap_pp": round(
                    max(v["apr"] for v in stats.values()) - min(v["apr"] for v in stats.values()), 2
                ),
                "Rationing_Gap_pp": round(
                    max(v["rat"] for v in stats.values()) - min(v["rat"] for v in stats.values()), 2
                ),
            }
        )
    return rows, gap


def main() -> None:
    # ==========================================================================
    # PART 2A: HOME CREDIT DEFAULT RISK (N = 307,511)
    # ==========================================================================
    hc_path = Path("application_train.csv")
    if not hc_path.is_file():
        raise FileNotFoundError(
            "Download 'application_train.csv' (307,511 rows) from "
            "https://www.kaggle.com/competitions/home-credit-default-risk and place it in root."
        )

    hc = pd.read_csv(hc_path)
    print(f"\n=== [HOME CREDIT] Loaded {hc.shape} ===")
    anom = hc["DAYS_EMPLOYED"] == 365243
    hc["DAYS_EMPLOYED_ANOM"] = anom.astype(int)
    hc.loc[anom, "DAYS_EMPLOYED"] = np.nan
    ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    hc["EXT_MISSING_COUNT"] = hc[ext_cols].isna().sum(axis=1)

    y_hc = hc["TARGET"].astype(int).to_numpy()
    idx = np.arange(len(hc))
    idx_tv, idx_te = train_test_split(idx, test_size=0.20, random_state=RANDOM_SEED, stratify=y_hc)
    idx_tr, idx_va = train_test_split(
        idx_tv, test_size=0.25, random_state=RANDOM_SEED, stratify=y_hc[idx_tv]
    )

    all_hc_cols = [c for c in HC_CONVENTIONAL_COLS + HC_NON_BUREAU_COLS if c in hc.columns]
    Xhc_tr = hc.iloc[idx_tr][all_hc_cols].reset_index(drop=True)
    Xhc_va = hc.iloc[idx_va][all_hc_cols].reset_index(drop=True)
    Xhc_te = hc.iloc[idx_te][all_hc_cols].reset_index(drop=True)
    yhc_tr, yhc_va, yhc_te = y_hc[idx_tr], y_hc[idx_va], y_hc[idx_te]

    hc_thin_te = hc["EXT_MISSING_COUNT"].to_numpy()[idx_te] >= 2
    hc_thick_te = hc["EXT_MISSING_COUNT"].to_numpy()[idx_te] == 0
    hc_gender_te = hc["CODE_GENDER"].fillna("Unknown").astype(str).to_numpy()[idx_te]
    hc_age_te = pd.cut(
        -hc["DAYS_BIRTH"].to_numpy()[idx_te] / 365.25,
        bins=[0, 30, 45, 60, 120],
        labels=["<30", "30-45", "45-60", "60+"],
    ).astype(str)
    spw_hc = float((yhc_tr == 0).sum() / max((yhc_tr == 1).sum(), 1))

    # 1. Home Credit Thin-File vs Thick-File Ablation
    hc_ablation_sets = {
        "Conventional_Only": HC_CONVENTIONAL_COLS,
        "NonBureau_NoGender": [c for c in HC_NON_BUREAU_COLS if c != "CODE_GENDER"],
        "Combined_WithGender": HC_CONVENTIONAL_COLS + HC_NON_BUREAU_COLS,
        "Combined_NoGender": HC_CONVENTIONAL_COLS
        + [c for c in HC_NON_BUREAU_COLS if c != "CODE_GENDER"],
    }
    hc_abl_rows, hc_abl_store = [], {}
    for sname, scols in hc_ablation_sets.items():
        tr_f, va_f, te_f = fit_transform_tabular(Xhc_tr, Xhc_va, Xhc_te, scols)
        m = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw_hc,
            tree_method="hist",
            eval_metric="auc",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        m.fit(tr_f, yhc_tr)
        va_raw, te_raw = m.predict_proba(va_f)[:, 1], m.predict_proba(te_f)[:, 1]
        va_pl, te_pl, _, te_is = calibrate_probabilities(va_raw, yhc_va, te_raw)
        hc_abl_store[sname] = {
            "te_pl": te_pl,
            "te_is": te_is,
            "thresh_pl": tune_f1_threshold(yhc_va, va_pl),
            "tr_f": tr_f,
            "te_f": te_f,
            "model": m,
        }
        for sub_lbl, msk in (
            ("Overall", np.ones(len(yhc_te), dtype=bool)),
            ("ThinFile_2PlusMiss", hc_thin_te),
            ("ThickFile_0Miss", hc_thick_te),
        ):
            hc_abl_rows.append(
                {
                    "Feature_Set": sname,
                    "Subgroup": sub_lbl,
                    "N_Test": int(msk.sum()),
                    "ROC_AUC": round(float(roc_auc_score(yhc_te[msk], te_pl[msk])), 4),
                    "PR_AUC": round(float(average_precision_score(yhc_te[msk], te_pl[msk])), 4),
                    "Brier_Platt": round(float(brier_score_loss(yhc_te[msk], te_pl[msk])), 4),
                    "Good_Rationed_Over24%": round(
                        float((breakeven_apr(te_pl[msk & (yhc_te == 0)]) > MRA_APR_CAP).mean() * 100),
                        2,
                    ),
                }
            )

    hc_abl_df = pd.DataFrame(hc_abl_rows)
    hc_abl_df.to_csv("p2_hc_ablation_thin_thick.csv", index=False)
    print("\n=== TABLE P2-1: HOME CREDIT THIN-FILE VS THICK-FILE ABLATION ===")
    print(hc_abl_df.to_string(index=False))

    for sub_lbl, msk in (
        ("Overall", np.ones(len(yhc_te), dtype=bool)),
        ("ThinFile_2PlusMiss", hc_thin_te),
        ("ThickFile_0Miss", hc_thick_te),
    ):
        diff, pval = paired_bootstrap_auc_pvalue(
            yhc_te[msk],
            hc_abl_store["Combined_NoGender"]["te_pl"][msk],
            hc_abl_store["Conventional_Only"]["te_pl"][msk],
        )
        print(
            f"  Paired Bootstrap ΔAUC (Combined_NoGender - Conventional) [{sub_lbl}]: "
            f"{diff:+.4f} (p={pval:.4f})"
        )

    # 2. Home Credit 4-Model Benchmark + Raw vs Platt vs Isotonic APR Pricing
    hc_cal_rows, hc_models_store = [], {}
    hc_no_gender_cols = HC_CONVENTIONAL_COLS + [
        c for c in HC_NON_BUREAU_COLS if c != "CODE_GENDER"
    ]
    tr_s, va_s, te_s = fit_transform_tabular(
        Xhc_tr, Xhc_va, Xhc_te, hc_no_gender_cols, scale_numeric=True
    )
    tr_u, va_u, te_u = fit_transform_tabular(
        Xhc_tr, Xhc_va, Xhc_te, hc_no_gender_cols, scale_numeric=False
    )

    for mname, model, scaled in make_models(spw_hc):
        tr_m, va_m, te_m = (tr_s, va_s, te_s) if scaled else (tr_u, va_u, te_u)
        model.fit(tr_m, yhc_tr)
        va_raw, te_raw = model.predict_proba(va_m)[:, 1], model.predict_proba(te_m)[:, 1]
        rows_m, cal_d = evaluate_calibration_and_apr(
            "HomeCredit", mname, yhc_va, yhc_te, va_raw, te_raw, thin_mask=hc_thin_te
        )
        hc_cal_rows.extend(rows_m)
        hc_models_store[mname] = {"model": model, "tr": tr_m, "te": te_m, **cal_d}

    # 3. Home Credit SHAP Stability (5 sub-draws + XGBoost vs LightGBM)
    print("\n--- Computing Home Credit SHAP Stability ---")
    rng = np.random.default_rng(RANDOM_SEED)
    shap_idx = rng.choice(len(te_u), size=min(2000, len(te_u)), replace=False)
    X_shap = te_u.iloc[shap_idx]
    seed_imps = []
    for s in range(5):
        s_rng = np.random.default_rng(100 + s)
        sub = s_rng.choice(len(tr_u), size=int(0.8 * len(tr_u)), replace=False)
        xm = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw_hc,
            tree_method="hist",
            eval_metric="auc",
            random_state=s,
            n_jobs=-1,
        )
        xm.fit(tr_u.iloc[sub], yhc_tr[sub])
        sv = shap.TreeExplainer(xm).shap_values(X_shap)
        if isinstance(sv, list):
            sv = sv[1]
        seed_imps.append(np.abs(sv).mean(axis=0))

    lgb_sv = shap.TreeExplainer(hc_models_store["LightGBM (Weighted)"]["model"]).shap_values(X_shap)
    if isinstance(lgb_sv, list):
        lgb_sv = lgb_sv[1]
    lgb_imp = np.abs(lgb_sv).mean(axis=0)

    rhos, jaccs = [], []
    for i in range(5):
        ti = set(np.argsort(seed_imps[i])[-10:])
        for j in range(i + 1, 5):
            rhos.append(float(spearmanr(seed_imps[i], seed_imps[j])[0]))
            tj = set(np.argsort(seed_imps[j])[-10:])
            jaccs.append(len(ti & tj) / len(ti | tj))
    mean_xgb_imp = np.mean(seed_imps, axis=0)
    cross_rho = float(spearmanr(mean_xgb_imp, lgb_imp)[0])
    top_xgb = set(np.argsort(mean_xgb_imp)[-10:])
    top_lgb = set(np.argsort(lgb_imp)[-10:])
    cross_jacc = len(top_xgb & top_lgb) / len(top_xgb | top_lgb)

    shap_stab_df = pd.DataFrame(
        [
            {
                "Comparison": "XGBoost_5_Subsample_Mean",
                "Spearman_Rho": round(float(np.mean(rhos)), 4),
                "Top10_Jaccard": round(float(np.mean(jaccs)), 4),
            },
            {
                "Comparison": "XGBoost_vs_LightGBM",
                "Spearman_Rho": round(cross_rho, 4),
                "Top10_Jaccard": round(cross_jacc, 4),
            },
        ]
    )
    shap_stab_df.to_csv("p2_hc_shap_stability.csv", index=False)
    top_shap_df = (
        pd.DataFrame(
            {
                "Feature": list(tr_u.columns),
                "XGB_Mean_Abs_SHAP": mean_xgb_imp,
                "LGB_Mean_Abs_SHAP": lgb_imp,
            }
        )
        .sort_values("XGB_Mean_Abs_SHAP", ascending=False)
        .head(12)
    )
    top_shap_df.to_csv("p2_hc_shap_top12.csv", index=False)
    print("\n=== TABLE P2-SHAP: HOME CREDIT SHAP STABILITY ===")
    print(shap_stab_df.to_string(index=False))

    # 4. Home Credit Fairness Audit (With vs Without CODE_GENDER)
    fair_rows, fair_gaps = [], []
    for vname in ("Combined_WithGender", "Combined_NoGender", "NonBureau_NoGender"):
        d = hc_abl_store[vname]
        for attr_lbl, attr_arr in (("Gender", hc_gender_te), ("AgeGroup", hc_age_te)):
            r_g, g_g = compute_fairness_and_apr_gaps(
                "HomeCredit", vname, yhc_te, d["te_pl"], d["thresh_pl"], attr_arr, attr_lbl
            )
            fair_rows.extend(r_g)
            fair_gaps.append(g_g)

    # ==========================================================================
    # PART 2B: TAIWAN CREDIT DEFAULT EXTERNAL VALIDATION (N = 30,000)
    # ==========================================================================
    tw_candidates = [
        p for p in sorted(Path(".").glob("*.csv"))
        if any(k in p.name.lower() for k in ("taiwan", "uci", "credit_card", "credit card"))
        and not p.name.lower().startswith(("bgd_table", "p2_"))
    ]
    tw_cal_rows = []

    if tw_candidates:
        tw_path = tw_candidates[0]
        tw = pd.read_csv(tw_path)
        print(f"\n=== [TAIWAN CREDIT] Loaded {tw_path.name} | Shape: {tw.shape} ===")
        target_tw = next(c for c in tw.columns if "default" in c.lower() or c.lower() == "y")
        drop_ids = [c for c in tw.columns if c.lower() in {"id", "unnamed: 0"}]
        tw = tw.drop(columns=drop_ids)

        for cat_c in ("SEX", "EDUCATION", "MARRIAGE"):
            if cat_c in tw.columns:
                tw[cat_c] = tw[cat_c].astype(str)

        y_tw = tw[target_tw].astype(int).to_numpy()
        tw_feats_with_sex = [c for c in tw.columns if c != target_tw]
        tw_feats_no_sex = [c for c in tw_feats_with_sex if c != "SEX"]

        idx2 = np.arange(len(tw))
        i2_tv, i2_te = train_test_split(idx2, test_size=0.20, random_state=RANDOM_SEED, stratify=y_tw)
        i2_tr, i2_va = train_test_split(
            i2_tv, test_size=0.25, random_state=RANDOM_SEED, stratify=y_tw[i2_tv]
        )
        Xtw_tr = tw.iloc[i2_tr].reset_index(drop=True)
        Xtw_va = tw.iloc[i2_va].reset_index(drop=True)
        Xtw_te = tw.iloc[i2_te].reset_index(drop=True)
        ytw_tr, ytw_va, ytw_te = y_tw[i2_tr], y_tw[i2_va], y_tw[i2_te]
        spw_tw = float((ytw_tr == 0).sum() / max((ytw_tr == 1).sum(), 1))

        # 1=Male, 2=Female in UCI Taiwan dataset
        tw_gender_te = np.where(tw["SEX"].to_numpy()[i2_te] == "2", "F", "M")
        tw_age_te = pd.cut(
            pd.to_numeric(tw["AGE"].to_numpy()[i2_te], errors="coerce"),
            bins=[0, 30, 45, 60, 120],
            labels=["<30", "30-45", "45-60", "60+"],
        ).astype(str)

        tr2_s, va2_s, te2_s = fit_transform_tabular(
            Xtw_tr, Xtw_va, Xtw_te, tw_feats_no_sex, scale_numeric=True
        )
        tr2_u, va2_u, te2_u = fit_transform_tabular(
            Xtw_tr, Xtw_va, Xtw_te, tw_feats_no_sex, scale_numeric=False
        )

        for mname, model, scaled in make_models(spw_tw):
            tr_m, va_m, te_m = (tr2_s, va2_s, te2_s) if scaled else (tr2_u, va2_u, te2_u)
            model.fit(tr_m, ytw_tr)
            va_raw, te_raw = model.predict_proba(va_m)[:, 1], model.predict_proba(te_m)[:, 1]
            rows_m, _ = evaluate_calibration_and_apr(
                "TaiwanCredit", mname, ytw_va, ytw_te, va_raw, te_raw
            )
            tw_cal_rows.extend(rows_m)

        # Fairness with vs without SEX on Taiwan Credit (Platt-calibrated XGBoost)
        for vname, vcols in (
            ("Combined_WithGender", tw_feats_with_sex),
            ("Combined_NoGender", tw_feats_no_sex),
        ):
            tr_v, va_v, te_v = fit_transform_tabular(Xtw_tr, Xtw_va, Xtw_te, vcols)
            xm = XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=spw_tw,
                tree_method="hist",
                eval_metric="auc",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )
            xm.fit(tr_v, ytw_tr)
            va_pl, te_pl, _, _ = calibrate_probabilities(
                xm.predict_proba(va_v)[:, 1], ytw_va, xm.predict_proba(te_v)[:, 1]
            )
            th_pl = tune_f1_threshold(ytw_va, va_pl)
            for attr_lbl, attr_arr in (("Gender", tw_gender_te), ("AgeGroup", tw_age_te)):
                r_g, g_g = compute_fairness_and_apr_gaps(
                    "TaiwanCredit", vname, ytw_te, te_pl, th_pl, attr_arr, attr_lbl
                )
                fair_rows.extend(r_g)
                fair_gaps.append(g_g)
    else:
        print("\nNote: Taiwan Credit CSV ('UCI_Credit_Card.csv') not found; skipping Taiwan external validation.")

    # Save Combined Calibration + APR Pricing & Fairness Tables
    cal_df = pd.DataFrame(hc_cal_rows + tw_cal_rows)
    cal_df.to_csv("p2_calibration_apr_pricing.csv", index=False)
    pd.DataFrame(fair_rows).to_csv("p2_fairness_detailed.csv", index=False)
    gaps_df = pd.DataFrame(fair_gaps)
    gaps_df.to_csv("p2_fairness_apr_gaps.csv", index=False)

    print("\n=== TABLE P2-2: CALIBRATION & BREAK-EVEN APR RATIONING (2 COUNTRIES) ===")
    print(cal_df.to_string(index=False))
    print("\n=== TABLE P2-3: FAIRNESS & APR GAPS (WITH VS WITHOUT GENDER) ===")
    print(gaps_df.to_string(index=False))

    # ==========================================================================
    # PUBLICATION FIGURES (Part 2)
    # ==========================================================================
    is_interactive = plt.get_backend().lower() != "agg"

    # Figure P2-1: Raw vs Platt vs Isotonic Break-Even APR Rationing
    xgb_cal_plot = cal_df[cal_df["Model"] == "XGBoost (Weighted)"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=xgb_cal_plot, x="Dataset", y="Good_Rationed_Over24%", hue="Calibration", ax=axes[0])
    axes[0].set_title("Good Borrowers Priced Above 24% MRA Cap (XGBoost Weighted)")
    axes[0].set_ylabel("Creditworthy Borrowers Rationed Out (%)")
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.1f%%", fontsize=8.5, padding=2)

    sns.barplot(data=xgb_cal_plot, x="Dataset", y="Mean_Good_APR_%", hue="Calibration", ax=axes[1])
    axes[1].axhline(24.0, color="crimson", ls="--", lw=1.2, label="24% MRA Cap")
    axes[1].set_title("Mean Assigned Break-Even APR for Good Borrowers")
    axes[1].set_ylabel("Break-Even APR (%)")
    for c in axes[1].containers:
        axes[1].bar_label(c, fmt="%.1f%%", fontsize=8.5, padding=2)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("fig_p2_1_apr_miscalibration_cost.png", dpi=150)
    if is_interactive:
        plt.show()
    plt.close(fig)

    # Figure P2-2: Home Credit Thin-File vs Thick-File Ablation & SHAP Top 12
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    sns.barplot(data=hc_abl_df, x="Subgroup", y="ROC_AUC", hue="Feature_Set", ax=axes[0])
    axes[0].set_ylim(0.50, 0.80)
    axes[0].set_title("Home Credit Ablation: Thin-File vs. Thick-File ROC-AUC")
    axes[0].legend(fontsize=7.5, loc="lower right")

    sns.barplot(data=top_shap_df, x="XGB_Mean_Abs_SHAP", y="Feature", color="#2b6cb0", ax=axes[1])
    axes[1].set_title(
        f"Top 12 SHAP Predictors (5-Draw ρ={np.mean(rhos):.3f}; LGB ρ={cross_rho:.3f})",
        fontsize=10.5,
    )
    axes[1].set_xlabel("Mean |SHAP Value| (XGBoost)")
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.savefig("fig_p2_2_ablation_and_shap.png", dpi=150)
    if is_interactive:
        plt.show()
    plt.close(fig)

    print(
        "\nPart 2 Complete! Saved: p2_hc_ablation_thin_thick.csv, "
        "p2_calibration_apr_pricing.csv, p2_fairness_detailed.csv, "
        "p2_fairness_apr_gaps.csv, p2_hc_shap_stability.csv, p2_hc_shap_top12.csv, "
        "fig_p2_1_apr_miscalibration_cost.png, fig_p2_2_ablation_and_shap.png"
    )


if __name__ == "__main__":
    main()
