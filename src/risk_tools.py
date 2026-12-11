"""
项目三核心工具链：确定性风控大盘异动检测、Mix vs Rate 结构拆解、多维根因下钻、CSI 监控与应急策略仿真
支持双场景：
  - credit: 项目一 Lending Club 消费信贷（33.6 万笔）
  - fraud:  项目二 Sparkov 支付交易反欺诈（185.2 万笔）
"""
from pathlib import Path
import numpy as np
import pandas as pd

CREDIT_PATH = Path(r"D:\Projects\金融风控\01_credit_risk_lending_club\data\processed\feature_mart.parquet")
FRAUD_PATH = Path(r"D:\Projects\金融风控\02_fraud_detection_ecommerce\data\processed\fraud_feature_mart.parquet")

SCENARIO_CONFIG = {
    "credit": {
        "name": "消费信贷大盘坏账异动排查 (Lending Club)",
        "path": CREDIT_PATH,
        "ym_col": "issue_ym",
        "target_col": "target",
        "amt_col": "loan_amnt",
        "unit": "%",
        "scale": 100.0,
        "dims": ["term_months", "bm_grade", "purpose", "home_ownership", "verification_status"],
        "csi_cols": ["dti", "revol_util", "loan_to_income", "annual_inc", "loan_amnt", "credit_history_months"],
        "default_base_yms": ("2012-01", "2014-06"),
        "default_curr_yms": ("2015-01", "2015-12"),
    },
    "fraud": {
        "name": "支付交易反欺诈突袭异动排查 (Sparkov)",
        "path": FRAUD_PATH,
        "ym_col": "ym",
        "target_col": "label",
        "amt_col": "amount",
        "unit": "bps",
        "scale": 10000.0,
        "dims": ["category", "night_flag", "amt_bucket", "location"],
        "csi_cols": ["amount", "acct_cnt_1h", "acct_cnt_24h", "amt_ratio_to_7d_avg", "amt_ratio_to_hist_avg", "merch_train_fraud_rate"],
        "default_base_yms": ("2020-01", "2020-04"),
        "default_curr_yms": ("2020-05", "2020-05"),
    },
}


def load_scenario_data(scenario: str) -> pd.DataFrame:
    cfg = SCENARIO_CONFIG[scenario]
    if scenario == "credit":
        cols = ["issue_ym", "target", "loan_amnt", "term_months", "bm_grade", "purpose",
                "home_ownership", "verification_status", "dti", "revol_util", "loan_to_income",
                "annual_inc", "credit_history_months"]
        df = pd.read_parquet(cfg["path"], columns=cols)
        df["term_months"] = df["term_months"].astype(str) + "期"
    else:
        cols = ["ym", "label", "amount", "category", "is_night_22_03", "location",
                "acct_cnt_1h", "acct_cnt_24h", "amt_ratio_to_7d_avg", "amt_ratio_to_hist_avg",
                "merch_train_fraud_rate"]
        df = pd.read_parquet(cfg["path"], columns=cols)
        df["night_flag"] = np.where(df["is_night_22_03"] == 1, "深夜(22-03点)", "白天(04-21点)")
        df["amt_bucket"] = pd.cut(
            df["amount"],
            bins=[-1, 100, 300, 700, 1200, 1e9],
            labels=["<$100", "$100-$300", "$300-$700", "$700-$1200(高危带)", ">=$1200"],
        ).astype(str)
    return df


def detect_anomalies(df: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """工具 1：按自然月计算大盘风险趋势，并用滚动 Z-Score + 环比波动自动标记异动月份"""
    cfg = SCENARIO_CONFIG[scenario]
    ym_col, t_col, a_col, scale = cfg["ym_col"], cfg["target_col"], cfg["amt_col"], cfg["scale"]

    m = (
        df.groupby(ym_col, observed=False)
        .agg(
            volume=(t_col, "count"),
            bad_cnt=(t_col, "sum"),
            gmv_m=(a_col, lambda s: round(s.sum() / 1e6, 2)),
        )
        .reset_index()
        .sort_values(ym_col)
    )
    m["risk_rate"] = (m["bad_cnt"] * scale / m["volume"]).round(2)
    m["rolling_mean"] = m["risk_rate"].shift(1).rolling(window=4, min_periods=2).mean()
    m["rolling_std"] = m["risk_rate"].shift(1).rolling(window=4, min_periods=2).std().replace(0, np.nan)
    m["z_score"] = ((m["risk_rate"] - m["rolling_mean"]) / m["rolling_std"]).round(2)
    m["mom_pct"] = (m["risk_rate"].pct_change() * 100.0).round(1)
    m["is_anomaly"] = (m["z_score"] >= 1.8) | (m["mom_pct"] >= 25.0)
    return m


def decompose_mix_rate(base_df: pd.DataFrame, curr_df: pd.DataFrame, dim_col: str, target_col: str, scale: float) -> dict:
    """
    工具 2：Oaxaca 结构效应 (Mix Effect) vs 质量效应 (Rate Effect) 精确数学拆解
      Total Delta = Mix Effect + Rate Effect + Interaction
    """
    g0 = base_df.groupby(dim_col, observed=False)[target_col].agg(cnt0="count", r0="mean")
    g1 = curr_df.groupby(dim_col, observed=False)[target_col].agg(cnt1="count", r1="mean")
    g = g0.join(g1, how="outer").fillna(0.0)
    g["w0"] = g["cnt0"] / max(len(base_df), 1)
    g["w1"] = g["cnt1"] / max(len(curr_df), 1)

    mix_eff = float(((g["w1"] - g["w0"]) * g["r0"]).sum() * scale)
    rate_eff = float((g["w0"] * (g["r1"] - g["r0"])).sum() * scale)
    inter_eff = float(((g["w1"] - g["w0"]) * (g["r1"] - g["r0"])).sum() * scale)
    total_delta = float((curr_df[target_col].mean() - base_df[target_col].mean()) * scale)

    return {
        "dimension": dim_col,
        "base_rate": round(float(base_df[target_col].mean()) * scale, 2),
        "curr_rate": round(float(curr_df[target_col].mean()) * scale, 2),
        "total_delta": round(total_delta, 2),
        "mix_effect": round(mix_eff, 2),
        "rate_effect": round(rate_eff, 2),
        "interaction": round(inter_eff, 2),
        "dominant_driver": "结构变化 (Mix Effect)" if abs(mix_eff) > abs(rate_eff) else "同类客群质量恶化 (Rate Effect)",
    }


def drill_down_root_causes(base_df: pd.DataFrame, curr_df: pd.DataFrame, dims: list[str], target_col: str, scale: float) -> pd.DataFrame:
    """工具 3：多维根因下钻，量化每个细分切片对大盘风险抬升的精确贡献度"""
    rows = []
    for d in dims:
        g0 = base_df.groupby(d, observed=False)[target_col].agg(cnt0="count", r0="mean")
        g1 = curr_df.groupby(d, observed=False)[target_col].agg(cnt1="count", r1="mean")
        g = g0.join(g1, how="outer").fillna(0.0)
        g["w0"] = g["cnt0"] / max(len(base_df), 1)
        g["w1"] = g["cnt1"] / max(len(curr_df), 1)
        g["contrib"] = (g["w1"] * g["r1"] - g["w0"] * g["r0"]) * scale

        for val, r in g.iterrows():
            if r["cnt1"] < 30:
                continue
            rows.append({
                "维度": d,
                "切片值": str(val),
                "基线占比_%": round(r["w0"] * 100, 2),
                "异动期占比_%": round(r["w1"] * 100, 2),
                "基线风险": round(r["r0"] * scale, 2),
                "异动期风险": round(r["r1"] * scale, 2),
                "风险变化": round((r["r1"] - r["r0"]) * scale, 2),
                "对大盘贡献": round(r["contrib"], 2),
                "异动期笔数": int(r["cnt1"]),
            })
    res = pd.DataFrame(rows).sort_values("对大盘贡献", ascending=False).reset_index(drop=True)
    return res


def compute_feature_csi(base_df: pd.DataFrame, curr_df: pd.DataFrame, num_cols: list[str], n_bins: int = 10) -> pd.DataFrame:
    """工具 4：核心风控特征 CSI 漂移诊断"""
    eps = 1e-6
    rows = []
    for col in num_cols:
        e = base_df[col].dropna().values.astype(float)
        a = curr_df[col].dropna().values.astype(float)
        if len(e) < 50 or len(a) < 50:
            continue
        edges = np.unique(np.percentile(e, np.linspace(0, 100, n_bins + 1)))
        if len(edges) < 3:
            csi = 0.0
        else:
            edges[0], edges[-1] = -np.inf, np.inf
            ec, _ = np.histogram(e, bins=edges)
            ac, _ = np.histogram(a, bins=edges)
            ep = np.clip(ec / max(ec.sum(), 1), eps, 1)
            ap = np.clip(ac / max(ac.sum(), 1), eps, 1)
            csi = float(np.sum((ap - ep) * np.log(ap / ep)))
        status = "🔴 显著漂移" if csi >= 0.25 else ("🟡 轻度漂移" if csi >= 0.10 else "🟢 稳定")
        rows.append({
            "特征": col,
            "基线均值": round(float(np.mean(e)), 3),
            "异动期均值": round(float(np.mean(a)), 3),
            "均值变化_%": round((np.mean(a) - np.mean(e)) * 100.0 / max(abs(np.mean(e)), 1e-6), 1),
            "CSI": round(csi, 4),
            "状态": status,
        })
    return pd.DataFrame(rows).sort_values("CSI", ascending=False).reset_index(drop=True)


def simulate_emergency_actions(curr_df: pd.DataFrame, top_slices: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """工具 5：针对定位到的 Top 异动根因切片，自动仿真 3 套应急收紧方案的降险与规模权衡"""
    cfg = SCENARIO_CONFIG[scenario]
    t_col, a_col, scale = cfg["target_col"], cfg["amt_col"], cfg["scale"]
    orig_rate = float(curr_df[t_col].mean()) * scale
    orig_vol = len(curr_df)
    orig_gmv = float(curr_df[a_col].sum())

    # 选出不同维度的 Top 2 高危切片做单点与组合收紧仿真
    chosen = []
    seen_dims = set()
    for _, r in top_slices.iterrows():
        if r["维度"] not in seen_dims and r["异动期风险"] > orig_rate * 1.25:
            chosen.append((r["维度"], r["切片值"]))
            seen_dims.add(r["维度"])
        if len(chosen) >= 2:
            break

    plans = []
    if len(chosen) >= 1:
        d1, v1 = chosen[0]
        m1 = curr_df[d1].astype(str) == v1
        plans.append((f"方案1 (精准点刹): 拦截/拒贷 [{d1}={v1}]", ~m1))
    if len(chosen) >= 2:
        d1, v1 = chosen[0]
        d2, v2 = chosen[1]
        m1 = curr_df[d1].astype(str) == v1
        m2 = curr_df[d2].astype(str) == v2
        plans.append((f"方案2 (交叉收紧): 仅拦截 [{d1}={v1} 且 {d2}={v2}]", ~(m1 & m2)))
        plans.append((f"方案3 (强力熔断): 同时拦截 [{d1}={v1}] 或 [{d2}={v2}]", ~(m1 | m2)))

    out = []
    for pname, keep_mask in plans:
        sub = curr_df[keep_mask]
        new_rate = float(sub[t_col].mean()) * scale if len(sub) > 0 else 0.0
        out.append({
            "应急处置方案": pname,
            "保留通过率_%": round(len(sub) * 100.0 / orig_vol, 2),
            "保留GMV占比_%": round(float(sub[a_col].sum()) * 100.0 / max(orig_gmv, 1), 2),
            f"处置前风险({cfg['unit']})": round(orig_rate, 2),
            f"处置后风险({cfg['unit']})": round(new_rate, 2),
            f"风险压降({cfg['unit']})": round(new_rate - orig_rate, 2),
            "风险降幅_%": round((new_rate - orig_rate) * 100.0 / max(orig_rate, 1e-6), 1),
        })
    return pd.DataFrame(out)
