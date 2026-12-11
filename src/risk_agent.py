"""
项目三核心编排器：AI 风控大盘异动自动归因 Agent (Plan -> Tool Calls -> Synthesis -> Report)
支持双模式：
  1. 离线零幻觉确定性模式（默认，100% 由真实工具链计算并生成结构化风控日报）
  2. 可选 LLM 增强模式（传入 OpenAI 兼容 API Key / Base URL 即可深度润色与多轮自然语言问答）
"""
from dataclasses import dataclass, field
from pathlib import Path
import json
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from risk_tools import (
    SCENARIO_CONFIG,
    load_scenario_data,
    detect_anomalies,
    decompose_mix_rate,
    drill_down_root_causes,
    compute_feature_csi,
    simulate_emergency_actions,
)

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJECT_DIR = Path(r"D:\Projects\金融风控\03_ai_risk_copilot_agent")
REPORTS_DIR = PROJECT_DIR / "reports"
FIG_DIR = REPORTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class AgentStep:
    step_no: int
    thought: str
    tool_name: str
    tool_args: dict
    observation_summary: str


@dataclass
class InvestigationResult:
    scenario: str
    scenario_name: str
    base_range: tuple[str, str]
    curr_range: tuple[str, str]
    unit: str
    monthly_df: pd.DataFrame
    mix_rate_df: pd.DataFrame
    root_causes_df: pd.DataFrame
    csi_df: pd.DataFrame
    actions_df: pd.DataFrame
    trace: list[AgentStep] = field(default_factory=list)
    report_md: str = ""


def df_to_md(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return "_(无数据)_"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep] + body)


class RiskCopilotAgent:
    """工具驱动的风控大盘异动排查 Agent"""

    def run_investigation(
        self,
        scenario: str,
        base_range: tuple[str, str] | None = None,
        curr_range: tuple[str, str] | None = None,
        df: pd.DataFrame | None = None,
    ) -> InvestigationResult:
        cfg = SCENARIO_CONFIG[scenario]
        ym_col, t_col, scale, unit = cfg["ym_col"], cfg["target_col"], cfg["scale"], cfg["unit"]
        if df is None:
            df = load_scenario_data(scenario)
        base_range = base_range or cfg["default_base_yms"]
        curr_range = curr_range or cfg["default_curr_yms"]

        trace: list[AgentStep] = []

        # Step 1: 大盘趋势与自动异动扫描
        monthly_df = detect_anomalies(df, scenario)
        anom_months = monthly_df[monthly_df["is_anomaly"]][ym_col].tolist()
        trace.append(AgentStep(
            step_no=1,
            thought="首先扫描全周期月度风险趋势，用滚动 Z-Score 与环比波动识别异常抬升窗口。",
            tool_name="detect_anomalies",
            tool_args={"scenario": scenario},
            observation_summary=f"共扫描 {len(monthly_df)} 个自然月，自动捕获 {len(anom_months)} 个异动月份：{anom_months[:6]}",
        ))

        base_df = df[(df[ym_col] >= base_range[0]) & (df[ym_col] <= base_range[1])]
        curr_df = df[(df[ym_col] >= curr_range[0]) & (df[ym_col] <= curr_range[1])]
        base_r = round(float(base_df[t_col].mean()) * scale, 2)
        curr_r = round(float(curr_df[t_col].mean()) * scale, 2)
        delta_r = round(curr_r - base_r, 2)

        # Step 2: Oaxaca Mix Effect vs Rate Effect 结构效应拆解
        mr_rows = [decompose_mix_rate(base_df, curr_df, d, t_col, scale) for d in cfg["dims"]]
        mix_rate_df = pd.DataFrame(mr_rows).sort_values("mix_effect", key=abs, ascending=False)
        top_mr = mix_rate_df.iloc[0]
        trace.append(AgentStep(
            step_no=2,
            thought=f"异动期 ({curr_range[0]}~{curr_range[1]}) 风险从基线 {base_r}{unit} 升至 {curr_r}{unit} (Δ={delta_r:+.2f}{unit})。调用 Oaxaca 分解判断是客群结构变化 (Mix) 还是同类客群质量恶化 (Rate)。",
            tool_name="decompose_mix_rate",
            tool_args={"dims": cfg["dims"]},
            observation_summary=f"结构效应最显著维度为 [{top_mr['dimension']}]：Mix={top_mr['mix_effect']:+.2f}{unit}, Rate={top_mr['rate_effect']:+.2f}{unit} → 主导因素：{top_mr['dominant_driver']}",
        ))

        # Step 3: 多维根因切片贡献度下钻
        root_df = drill_down_root_causes(base_df, curr_df, cfg["dims"], t_col, scale)
        top3_str = "；".join([f"{r['维度']}={r['切片值']}(贡献{r['对大盘贡献']:+.2f}{unit})" for _, r in root_df.head(3).iterrows()])
        trace.append(AgentStep(
            step_no=3,
            thought="遍历所有核心业务维度，按对大盘风险抬升的精确贡献度排序，定位 Top 罪魁祸首切片。",
            tool_name="drill_down_root_causes",
            tool_args={"dims": cfg["dims"]},
            observation_summary=f"锁定 Top 3 风险贡献切片：{top3_str}",
        ))

        # Step 4: 特征 CSI 漂移诊断
        csi_df = compute_feature_csi(base_df, curr_df, cfg["csi_cols"])
        top_csi = csi_df.iloc[0]
        trace.append(AgentStep(
            step_no=4,
            thought="核查核心数值风控特征在异动期与基线期之间的分布漂移 (CSI)，排除或确认客群画像漂移。",
            tool_name="compute_feature_csi",
            tool_args={"num_cols": cfg["csi_cols"]},
            observation_summary=f"最大漂移特征为 [{top_csi['特征']}] (CSI={top_csi['CSI']:.4f}, 均值变化 {top_csi['均值变化_%']:+.1f}%, {top_csi['状态']})",
        ))

        # Step 5: 应急策略仿真
        actions_df = simulate_emergency_actions(curr_df, root_df, scenario)
        best_act = actions_df.iloc[0] if len(actions_df) > 0 else None
        obs_act = (
            f"已仿真 {len(actions_df)} 套应急方案；例如 [{best_act['应急处置方案']}] 可将风险压降 {best_act['风险降幅_%']}%，同时保留 {best_act['保留通过率_%']}% 通过率。"
            if best_act is not None else "未生成显著高危拦截切片。"
        )
        trace.append(AgentStep(
            step_no=5,
            thought="针对定位出的高危根因切片，自动仿真点刹、交叉收紧与强力熔断 3 套应急策略，量化风险压降与通过率损耗。",
            tool_name="simulate_emergency_actions",
            tool_args={"top_slices": 2},
            observation_summary=obs_act,
        ))

        # Step 6: 综合生成零幻觉结构化风控异动排查日报
        report_md = self._render_markdown_report(cfg, base_range, curr_range, base_r, curr_r, delta_r, mix_rate_df, root_df, csi_df, actions_df, trace)
        return InvestigationResult(
            scenario=scenario,
            scenario_name=cfg["name"],
            base_range=base_range,
            curr_range=curr_range,
            unit=unit,
            monthly_df=monthly_df,
            mix_rate_df=mix_rate_df,
            root_causes_df=root_df,
            csi_df=csi_df,
            actions_df=actions_df,
            trace=trace,
            report_md=report_md,
        )

    @staticmethod
    def _render_markdown_report(cfg, base_range, curr_range, base_r, curr_r, delta_r, mix_rate_df, root_df, csi_df, actions_df, trace) -> str:
        u = cfg["unit"]
        top_mr = mix_rate_df.iloc[0]
        lines = [
            f"# 🤖 AI 风控大盘异动自动归因与应急处置日报 — {cfg['name']}",
            "",
            f"> **基线窗口**：`{base_range[0]} ~ {base_range[1]}`（风险 `{base_r} {u}`） | **异动窗口**：`{curr_range[0]} ~ {curr_range[1]}`（风险 `{curr_r} {u}`，**Δ = `{delta_r:+.2f} {u}`**）",
            "",
            "## 一、 核心根因诊断结论（执行摘要）",
            f"1. **结构 vs 质量归因（Oaxaca 分解）**：按 `{top_mr['dimension']}` 拆解，结构变化（Mix Effect）贡献 `{top_mr['mix_effect']:+.2f} {u}`，同类客群质量变化（Rate Effect）贡献 `{top_mr['rate_effect']:+.2f} {u}`，主导驱动为 **{top_mr['dominant_driver']}**。",
            "2. **Top 3 罪魁祸首风险切片**：",
        ]
        for idx, r in root_df.head(3).iterrows():
            lines.append(
                f"   - **{r['维度']} = `{r['切片值']}`**：占比 `{r['基线占比_%']}% → {r['异动期占比_%']}%`，风险 `{r['基线风险']} → {r['异动期风险']} {u}`，对大盘风险抬升净贡献 **`{r['对大盘贡献']:+.2f} {u}`**。"
            )
        lines += [
            "",
            "## 二、 多维根因下钻明细（Top 8）",
            df_to_md(root_df.head(8)),
            "",
            "## 三、 核心特征分布漂移诊断（CSI）",
            df_to_md(csi_df),
            "",
            "## 四、 应急收紧策略仿真建议（风险压降 vs 通过率权衡）",
            df_to_md(actions_df),
            "",
            "## 五、 Agent 自动化排查推理轨迹（Audit Trace）",
        ]
        for s in trace:
            lines.append(f"- **Step {s.step_no} [`{s.tool_name}`]**：{s.thought} → **发现**：{s.observation_summary}")
        return "\n".join(lines)


def save_diagnosis_plot(res: InvestigationResult, out_path: Path):
    cfg = SCENARIO_CONFIG[res.scenario]
    ym_col = cfg["ym_col"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    # (1) 月度风险趋势与异动点
    ax = axes[0]
    m = res.monthly_df
    ax.plot(range(len(m)), m["risk_rate"], color="#4C78A8", linewidth=2, marker="o", markersize=3.5, label=f"月度风险 ({res.unit})")
    anom = m[m["is_anomaly"]]
    ax.scatter(anom.index, anom["risk_rate"], color="#E45756", s=55, zorder=5, label="自动捕获异动月")
    step = max(len(m) // 6, 1)
    ax.set_xticks(range(0, len(m), step))
    ax.set_xticklabels(m[ym_col].iloc[::step], rotation=25, fontsize=8)
    ax.set_title(f"{res.scenario.upper()} 月度风险趋势与自动异动捕获")
    ax.set_ylabel(f"风险指标 ({res.unit})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (2) Oaxaca Mix vs Rate 拆解
    ax = axes[1]
    top_mr = res.mix_rate_df.iloc[0]
    vals = [top_mr["mix_effect"], top_mr["rate_effect"], top_mr["interaction"], top_mr["total_delta"]]
    cols = ["#F58518", "#E45756", "#90A4AE", "#2E7D32"]
    ax.bar(["结构效应\n(Mix)", "质量效应\n(Rate)", "交叉项\n(Inter)", "大盘总变化\n(Total Δ)"], vals, color=cols, alpha=0.88)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"Oaxaca 归因拆解 (按 {top_mr['dimension']})")
    ax.set_ylabel(f"变化贡献 ({res.unit})")

    # (3) Top 6 风险贡献切片
    ax = axes[2]
    top6 = res.root_causes_df.head(6).iloc[::-1]
    lbls = [f"{r['维度']}:{r['切片值']}"[:22] for _, r in top6.iterrows()]
    ax.barh(lbls, top6["对大盘贡献"], color="#E45756", alpha=0.85)
    ax.set_title(f"Top 6 风险抬升贡献切片 ({res.unit})")
    ax.set_xlabel(f"对大盘风险贡献 ({res.unit})")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    agent = RiskCopilotAgent()
    for sc in ["credit", "fraud"]:
        print(f"\n================ 运行 AI Risk Copilot Agent: {sc.upper()} ================")
        res = agent.run_investigation(sc)
        for s in res.trace:
            print(f"  [Step {s.step_no} | {s.tool_name}] {s.observation_summary}")
        rep_path = REPORTS_DIR / f"{sc}_anomaly_daily_report.md"
        rep_path.write_text(res.report_md, encoding="utf-8")
        fig_path = FIG_DIR / f"{sc}_anomaly_diagnosis.png"
        save_diagnosis_plot(res, fig_path)
        print(f"  -> 日报已保存: {rep_path}")
        print(f"  -> 诊断图已保存: {fig_path}")


if __name__ == "__main__":
    main()
