"""Part 1 (Paper 3): Bangladesh Global Findex 2025 Microdata Econometric Analysis."""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
import seaborn as sns
import statsmodels.api as sm

warnings.filterwarnings("ignore")


def resolve_findex_path() -> Path:
    """Locate the raw Bangladesh Global Findex 2025 CSV in the working directory."""
    default_path = Path("Findex_Microdata_2025_updateBangladesh.csv")
    if default_path.is_file():
        return default_path

    candidates = [
        p for p in sorted(Path(".").glob("*.csv"))
        if "findex" in p.name.lower() and not p.name.lower().startswith(("bgd_table", "p2_"))
    ]
    if candidates:
        return candidates[0]

    raise FileNotFoundError(
        "Raw dataset not found. Download 'Findex_Microdata_2025_updateBangladesh.csv' "
        "from https://microdata.worldbank.org/catalog/7869 (Ref: BGD_2024_FINDEX_v02_M) "
        "and place it in the repository root."
    )


def fit_survey_logit_ame(
    data: pd.DataFrame, outcome: str, predictors: list[str], model_label: str
) -> pd.DataFrame:
    """Estimate probability-weighted Logit (Huber-White sandwich SEs) and Delta-method AMEs."""
    sub = data[[outcome, "wgt"] + predictors].dropna().copy()
    y = sub[outcome].to_numpy(dtype=float)
    X_df = sm.add_constant(sub[predictors].astype(float), has_constant="add")
    X = X_df.to_numpy(dtype=float)
    col_names = list(X_df.columns)

    n, k = X.shape
    w_norm = sub["wgt"].to_numpy(dtype=float)
    w_norm = w_norm * (n / w_norm.sum())

    glm = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=w_norm)
    res = glm.fit()
    beta = res.params
    p = res.mu

    # Exact finite-sample Huber-White probability-weight sandwich covariance: H^-1 M H^-1
    W_hess = w_norm * p * (1.0 - p)
    H = (X.T * W_hess) @ X
    H_inv = np.linalg.inv(H)
    scores = X * (w_norm * (y - p))[:, None]
    M = (n / (n - k)) * (scores.T @ scores)
    cov_beta = H_inv @ M @ H_inv
    se_beta = np.sqrt(np.diag(cov_beta))

    # Survey-weighted McFadden Pseudo-R2
    p_bar = np.average(y, weights=w_norm)
    ll_null = np.sum(w_norm * (y * np.log(p_bar) + (1 - y) * np.log(1 - p_bar)))
    p_clip = np.clip(p, 1e-12, 1 - 1e-12)
    ll_full = np.sum(w_norm * (y * np.log(p_clip) + (1 - y) * np.log(1 - p_clip)))
    pseudo_r2 = 1.0 - (ll_full / ll_null)

    # Weighted Average Marginal Effects (AMEs) + Delta-method SEs
    w_share = w_norm / w_norm.sum()
    rows = []
    for idx, name in enumerate(col_names):
        if name == "const":
            continue
        is_binary = set(np.unique(sub[name])).issubset({0.0, 1.0})
        if is_binary:
            X1 = X.copy()
            X0 = X.copy()
            X1[:, idx] = 1.0
            X0[:, idx] = 0.0
            p1 = 1.0 / (1.0 + np.exp(-X1 @ beta))
            p0 = 1.0 / (1.0 + np.exp(-X0 @ beta))
            ame = float(np.sum(w_share * (p1 - p0)))
            grad = np.sum(
                w_share[:, None] * ((p1 * (1 - p1))[:, None] * X1 - (p0 * (1 - p0))[:, None] * X0),
                axis=0,
            )
        else:
            dp_deta = p * (1.0 - p)
            ame = float(np.sum(w_share * dp_deta * beta[idx]))
            d2p = dp_deta * (1.0 - 2.0 * p)
            grad = np.sum(w_share[:, None] * (d2p * beta[idx])[:, None] * X, axis=0)
            grad[idx] += float(np.sum(w_share * dp_deta))

        se_ame = float(np.sqrt(max(grad @ cov_beta @ grad, 0.0)))
        z_stat = ame / se_ame if se_ame > 0 else np.nan
        pval = float(2 * (1 - norm.cdf(abs(z_stat)))) if not np.isnan(z_stat) else np.nan
        sig = "***" if pval < 0.01 else ("**" if pval < 0.05 else ("*" if pval < 0.10 else ""))

        rows.append(
            {
                "Model": model_label,
                "N": n,
                "Pseudo_R2": round(float(pseudo_r2), 4),
                "Predictor": name,
                "Logit_Beta": round(float(beta[idx]), 4),
                "Beta_SE": round(float(se_beta[idx]), 4),
                "AME_pp": round(ame * 100.0, 2),
                "AME_SE_pp": round(se_ame * 100.0, 2),
                "p_value": round(pval, 4),
                "Sig": sig,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    data_path = resolve_findex_path()
    df = pd.read_csv(data_path, low_memory=False)
    print(f"Loaded: {data_path.name} | N = {len(df)} | Cols = {df.shape[1]}")

    w = pd.to_numeric(df["wgt"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    work = pd.DataFrame(index=df.index)
    work["wgt"] = w
    work["is_female"] = (df["female"] == 1).astype(float)
    work["is_urban"] = (df["urbanicity"] == 2).astype(float)
    work["in_workforce"] = (df["emp_in"] == 1).astype(float)
    work["age"] = pd.to_numeric(df["age"], errors="coerce")
    work["educ"] = pd.to_numeric(df["educ"], errors="coerce")
    work["educ_sec_plus"] = np.where(work["educ"].notna(), (work["educ"] >= 2).astype(float), np.nan)
    work["inc_q"] = pd.to_numeric(df["inc_q"], errors="coerce")
    work["poor_40"] = (work["inc_q"] <= 2).astype(float)

    # Financial & connectivity indicators
    work["account"] = (df["account"] == 1).astype(float)
    work["account_fin"] = (df["account_fin"] == 1).astype(float)
    work["account_mob"] = (df["account_mob"] == 1).astype(float)
    work["anydigpayment"] = (df["anydigpayment"] == 1).astype(float)
    work["borrowed"] = (df["borrowed"] == 1).astype(float)
    work["saved"] = (df["saved"] == 1).astype(float)
    work["has_mobile"] = (df["con1"] == 1).astype(float)
    work["internet_use"] = (df["internet_use"] == 1).astype(float)
    work["has_id"] = (df["fin46"] == 1).astype(float)
    work["own_sim"] = ((df["con1"] == 1) & (df["con11"] == 1)).astype(float)
    work["daily_mobile"] = ((df["con1"] == 1) & (df["con12"] == 1)).astype(float)

    # Borrowing channels
    work["formal_bank_loan"] = (df["fin22a"] == 1).astype(float)
    work["formal_mfs_loan"] = (df["fin22a_1"] == 1).astype(float)
    work["formal_any_loan"] = ((df["fin22a"] == 1) | (df["fin22a_1"] == 1)).astype(float)
    work["informal_family_loan"] = (df["fin22b"] == 1).astype(float)
    work["informal_club_loan"] = (df["fin22c"] == 1).astype(float)
    work["food_on_credit"] = (df["fin22f"] == 1).astype(float)
    work["business_loan"] = (df["fin22e"] == 1).astype(float)
    work["health_loan"] = (df["fin22d"] == 1).astype(float)
    work["informal_only_borrower"] = (
        (work["borrowed"] == 1) & (work["formal_any_loan"] == 0)
    ).astype(float)

    work["connected_invisible_borrower"] = (
        (work["has_mobile"] == 1) & (work["borrowed"] == 1) & (work["formal_any_loan"] == 0)
    ).astype(float)
    work["fully_kyc_ready_invisible"] = (
        (work["has_mobile"] == 1)
        & (work["own_sim"] == 1)
        & (work["has_id"] == 1)
        & (work["borrowed"] == 1)
        & (work["formal_any_loan"] == 0)
    ).astype(float)

    def w_pct(series: pd.Series, mask: pd.Series | None = None) -> float:
        m = series.notna() if mask is None else (mask & series.notna())
        if m.sum() == 0:
            return np.nan
        return round(float(np.average(series[m], weights=work.loc[m, "wgt"]) * 100.0), 2)

    # ------------------------------------------------------------------
    # TABLE B1: National & Subgroup Credit-Invisibility Decomposition
    # ------------------------------------------------------------------
    subgroups = [
        ("All Adults (15+)", pd.Series(True, index=work.index)),
        ("Female", work["is_female"] == 1),
        ("Male", work["is_female"] == 0),
        ("Rural", work["is_urban"] == 0),
        ("Urban", work["is_urban"] == 1),
        ("Poorest 40% (Q1-Q2)", work["inc_q"] <= 2),
        ("Richest 60% (Q3-Q5)", work["inc_q"] >= 3),
        ("Primary Educ or Less", work["educ"] == 1),
        ("Secondary+ Educ", work["educ"] >= 2),
        ("In Workforce", work["in_workforce"] == 1),
    ]

    t1_rows = []
    for label, m in subgroups:
        t1_rows.append(
            {
                "Subgroup": label,
                "N_Unweighted": int(m.sum()),
                "Mobile_Phone_%": w_pct(work["has_mobile"], m),
                "Own_SIM_%": w_pct(work["own_sim"], m),
                "Foundational_ID_%": w_pct(work["has_id"], m),
                "Any_Account_%": w_pct(work["account"], m),
                "MFS_Account_%": w_pct(work["account_mob"], m),
                "Any_Borrow_%": w_pct(work["borrowed"], m),
                "Formal_Loan_%": w_pct(work["formal_any_loan"], m),
                "Informal_Only_Borrow_%": w_pct(work["informal_only_borrower"], m),
                "Mobile_Credit_Invisible_%": w_pct(work["connected_invisible_borrower"], m),
                "KYC_Ready_Invisible_%": w_pct(work["fully_kyc_ready_invisible"], m),
            }
        )

    table_b1 = pd.DataFrame(t1_rows)
    table_b1.to_csv("bgd_table1_visibility_gap.csv", index=False)
    print("\n=== TABLE B1: BANGLADESH DIGITAL VISIBILITY VS. CREDIT INVISIBILITY ===")
    print(table_b1.to_string(index=False))

    # ------------------------------------------------------------------
    # TABLE B2: Survey-Weighted Logit with Huber-White Sandwich SEs + AMEs
    # ------------------------------------------------------------------
    reg_df = work.copy()
    reg_df["age_10y"] = reg_df["age"] / 10.0

    base_predictors = [
        "is_female",
        "age_10y",
        "is_urban",
        "in_workforce",
        "educ_sec_plus",
        "inc_q",
        "has_mobile",
        "internet_use",
        "has_id",
    ]

    m1 = fit_survey_logit_ame(reg_df, "account_fin", base_predictors, "M1_Formal_Bank_Account")
    m2 = fit_survey_logit_ame(reg_df, "account_mob", base_predictors, "M2_Mobile_Money_Account")
    m3 = fit_survey_logit_ame(
        reg_df[reg_df["borrowed"] == 1],
        "formal_any_loan",
        base_predictors + ["account_mob"],
        "M3_Formal_Credit_Among_Borrowers",
    )

    table_b2 = pd.concat([m1, m2, m3], ignore_index=True)
    table_b2.to_csv("bgd_table2_econometrics_ame.csv", index=False)
    print("\n=== TABLE B2: SURVEY-WEIGHTED LOGIT AVERAGE MARGINAL EFFECTS (Percentage Points) ===")
    print(
        table_b2[["Model", "N", "Pseudo_R2", "Predictor", "AME_pp", "AME_SE_pp", "p_value", "Sig"]]
        .to_string(index=False)
    )

    # ------------------------------------------------------------------
    # TABLE B3: Barriers, Digital Safety, Fraud Exposure & Vulnerability
    # ------------------------------------------------------------------
    def conditional_yes_pct(col: str, label: str, universe: str) -> dict:
        s = df[col]
        valid = s.isin([1, 2])
        yes = (s == 1).astype(float)
        pct = (
            round(float(np.average(yes[valid], weights=work.loc[valid, "wgt"]) * 100.0), 2)
            if valid.sum() > 0
            else np.nan
        )
        return {
            "Category": universe,
            "Indicator": label,
            "Column": col,
            "Valid_N": int(valid.sum()),
            "Weighted_%": pct,
        }

    b3_items = [
        ("fin11d", "No Bank Account: Lack Money", "Unbanked Adults"),
        ("fin11b", "No Bank Account: Fees Too Expensive", "Unbanked Adults"),
        ("fin11e", "No Bank Account: Family Member Has One", "Unbanked Adults"),
        ("fin11a", "No Bank Account: Too Far Away", "Unbanked Adults"),
        ("fin11c", "No Bank Account: Lack Documentation", "Unbanked Adults"),
        ("fin11f", "No Bank Account: Lack Trust", "Unbanked Adults"),
        ("fin14d", "No MFS Account: Lack Money", "Non-MFS Adults"),
        ("fin14b", "No MFS Account: Too Expensive", "Non-MFS Adults"),
        ("fin14e", "No MFS Account: Worried About Security", "Non-MFS Adults"),
        ("fin14c", "No MFS Account: Lack Documentation", "Non-MFS Adults"),
        ("fin14a", "No MFS Account: Too Far Away", "Non-MFS Adults"),
        ("fin13e", "MFS User Asked for PIN/Password", "MFS Account Users"),
        ("fin13f", "MFS User Sent Money to Wrong Number", "MFS Account Users"),
        ("fin13d", "MFS User Stores Money in MFS Account", "MFS Account Users"),
        ("con11", "SIM Registered in Own Name", "Mobile Phone Owners"),
        ("con18", "Has PIN/Password Lock on Phone", "Mobile Phone Owners"),
        ("con14", "Can Read Text Messages (SMS)", "Mobile Phone Owners"),
        ("fin47", "Foundational ID Used Illegally w/o Permission", "ID Holders"),
        ("fin22f", "Purchased Food on Credit (Past 12 Mo)", "All Adults"),
        ("fin22b", "Borrowed from Family or Friends", "All Adults"),
        ("fin22d", "Borrowed for Health / Medical Needs", "All Adults"),
        ("fin22e", "Borrowed to Start/Operate a Business", "All Adults"),
        ("fin20", "Applied for Loan via Mobile Phone", "All Adults"),
        ("fin21", "Received Mobile Loan (of Applicants)", "Mobile Loan Applicants"),
        ("fin24c", "Experienced Severe Weather / Disaster (3 Yr)", "All Adults"),
    ]

    table_b3 = pd.DataFrame([conditional_yes_pct(c, l, u) for c, l, u in b3_items])
    m_fin24a = df["fin24a"].isin([1, 2, 3])
    m_fin24b = df["fin24b"].isin([1, 2, 3, 4])
    emerg_very_diff = round(
        float(np.average((df["fin24a"] == 1).astype(float)[m_fin24a], weights=work.loc[m_fin24a, "wgt"]) * 100.0),
        2,
    )
    buffer_lt_2wks = round(
        float(np.average((df["fin24b"] == 1).astype(float)[m_fin24b], weights=work.loc[m_fin24b, "wgt"]) * 100.0),
        2,
    )
    extra_b3 = pd.DataFrame(
        [
            {
                "Category": "Financial Vulnerability",
                "Indicator": "Emergency Funds in 30 Days: Very Difficult",
                "Column": "fin24a",
                "Valid_N": int(m_fin24a.sum()),
                "Weighted_%": emerg_very_diff,
            },
            {
                "Category": "Financial Vulnerability",
                "Indicator": "Income-Loss Buffer: Less Than 2 Weeks",
                "Column": "fin24b",
                "Valid_N": int(m_fin24b.sum()),
                "Weighted_%": buffer_lt_2wks,
            },
        ]
    )
    table_b3 = pd.concat([table_b3, extra_b3], ignore_index=True)
    table_b3.to_csv("bgd_table3_barriers_safety.csv", index=False)
    print("\n=== TABLE B3: BARRIERS, DIGITAL SAFETY & VULNERABILITY (Weighted %) ===")
    print(table_b3.to_string(index=False))

    is_interactive = plt.get_backend().lower() != "agg"

    # ------------------------------------------------------------------
    # FIGURE B1: Bangladesh Digital Visibility vs. Formal Credit Gap
    # ------------------------------------------------------------------
    plot_groups = [
        "All Adults (15+)", "Female", "Male", "Rural", "Urban",
        "Poorest 40% (Q1-Q2)", "Richest 60% (Q3-Q5)",
    ]
    p1 = table_b1[table_b1["Subgroup"].isin(plot_groups)].melt(
        id_vars="Subgroup",
        value_vars=["Mobile_Phone_%", "Any_Borrow_%", "Any_Account_%", "Formal_Loan_%"],
        var_name="Metric",
        value_name="Weighted_Pct",
    )
    metric_labels = {
        "Mobile_Phone_%": "Owns Mobile Phone",
        "Any_Borrow_%": "Borrowed (Past 12 Mo)",
        "Any_Account_%": "Has Any Account",
        "Formal_Loan_%": "Formal Bank/MFS Loan",
    }
    p1["Metric"] = p1["Metric"].map(metric_labels)

    plt.figure(figsize=(11, 5.5))
    sns.barplot(data=p1, x="Subgroup", y="Weighted_Pct", hue="Metric")
    plt.xticks(rotation=18, ha="right")
    plt.ylim(0, 100)
    plt.ylabel("Weighted Share of Adults (%)")
    plt.xlabel("")
    plt.title(
        "Bangladesh Global Findex 2025 (N=1,000): Mobile Connectivity & Borrowing vs. Formal Credit Access"
    )
    plt.legend(title="", ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    plt.tight_layout()
    plt.savefig("fig_bgd1_visibility_gap.png", dpi=150)
    if is_interactive:
        plt.show()
    plt.close()

    # ------------------------------------------------------------------
    # FIGURE B2: Econometric AMEs & Digital Security / Friction Signals
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    ame_plot = table_b2[
        table_b2["Model"].isin(["M2_Mobile_Money_Account", "M3_Formal_Credit_Among_Borrowers"])
    ].copy()
    pred_map = {
        "is_female": "Female",
        "age_10y": "Age (+10 yrs)",
        "is_urban": "Urban",
        "in_workforce": "In Workforce",
        "educ_sec_plus": "Secondary+ Educ",
        "inc_q": "Income Quintile (+1)",
        "has_mobile": "Owns Mobile Phone",
        "internet_use": "Uses Internet",
        "has_id": "Has Foundational ID",
        "account_mob": "Has MFS Account",
    }
    ame_plot["Label"] = ame_plot["Predictor"].map(pred_map)
    sns.barplot(data=ame_plot, y="Label", x="AME_pp", hue="Model", ax=axes[0])
    axes[0].axvline(0, color="black", lw=1, ls="--")
    axes[0].set_xlabel("Average Marginal Effect (Percentage Points)")
    axes[0].set_ylabel("")
    axes[0].set_title("Weighted Logit AMEs: MFS Ownership vs. Formal Borrowing")
    axes[0].legend(fontsize=8, loc="lower right")

    risk_cols = ["fin22f", "con18", "fin13e", "fin13f", "fin14e", "fin11c", "fin11f"]
    risk_df = table_b3[table_b3["Column"].isin(risk_cols)].sort_values("Weighted_%", ascending=True)
    axes[1].barh(risk_df["Indicator"], risk_df["Weighted_%"], color="#2b6cb0")
    for idx, val in enumerate(risk_df["Weighted_%"]):
        axes[1].text(val + 1.0, idx, f"{val:.1f}%", va="center", fontsize=8.5)
    axes[1].set_xlim(0, 75)
    axes[1].set_xlabel("Survey-Weighted Percentage (%)")
    axes[1].set_title("Informal Credit Friction & Digital Trust/Security Risks")

    plt.tight_layout()
    plt.savefig("fig_bgd2_ame_and_risks.png", dpi=150)
    if is_interactive:
        plt.show()
    plt.close(fig)

    print(
        "\nPart 1 Complete! Saved: bgd_table1_visibility_gap.csv, "
        "bgd_table2_econometrics_ame.csv, bgd_table3_barriers_safety.csv, "
        "fig_bgd1_visibility_gap.png, fig_bgd2_ame_and_risks.png"
    )


if __name__ == "__main__":
    main()
