r"""
项目三：AI 风控大盘异动自动归因与应急策略推演 Agent (Streamlit Copilot)
启动方式:
    D:\DevTools\PythonEnvs\main\python.exe -m streamlit run D:\Projects\金融风控\03_ai_risk_copilot_agent\app\streamlit_app.py --server.port 8503
"""
from pathlib import Path
import sys
import requests
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SRC_DIR = Path(r"D:\Projects\金融风控\03_ai_risk_copilot_agent\src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from risk_tools import SCENARIO_CONFIG, load_scenario_data
from risk_agent import RiskCopilotAgent

st.set_page_config(page_title="AI 风控异动归因 Copilot Agent", page_icon="🤖", layout="wide")


@st.cache_data
def get_data(scenario: str) -> pd.DataFrame:
    return load_scenario_data(scenario)


st.sidebar.title("🤖 AI Risk Copilot 控制台")
scenario_label = st.sidebar.radio(
    "选择风控业务场景",
    ["🏦 消费信贷大盘坏账排查 (Lending Club)", "🚨 支付交易反欺诈突袭排查 (Sparkov)"],
    index=0,
)
scenario = "credit" if "信贷" in scenario_label else "fraud"
cfg = SCENARIO_CONFIG[scenario]
df = get_data(scenario)
ym_list = sorted(df[cfg["ym_col"]].unique().tolist())

st.sidebar.subheader("基线窗口 vs 异动窗口")
b_def = cfg["default_base_yms"]
c_def = cfg["default_curr_yms"]
base_start = st.sidebar.selectbox("基线起月", ym_list, index=ym_list.index(b_def[0]))
base_end = st.sidebar.selectbox("基线止月", ym_list, index=ym_list.index(b_def[1]))
curr_start = st.sidebar.selectbox("异动起月", ym_list, index=ym_list.index(c_def[0]))
curr_end = st.sidebar.selectbox("异动止月", ym_list, index=ym_list.index(c_def[1]))

st.sidebar.divider()
st.sidebar.subheader("🔌 可选 LLM 增强（零幻觉工具模式默认开启）")
api_base = st.sidebar.text_input("OpenAI 兼容 Base URL", value="https://api.deepseek.com/v1")
api_key = st.sidebar.text_input("API Key（留空则纯离线确定性模式）", type="password")
model_name = st.sidebar.text_input("模型名称", value="deepseek-chat")

agent = RiskCopilotAgent()
res = agent.run_investigation(scenario, (base_start, base_end), (curr_start, curr_end), df=df)

st.title("🤖 AI 风控大盘异动自动归因与应急策略推演 Agent")
st.caption(f"当前场景：**{cfg['name']}** | 架构：确定性风控工具链（控制图 + Oaxaca 结构拆解 + 多维下钻 + CSI + 应急仿真）+ Agent 编排")

# 顶部 KPI
top_mr = res.mix_rate_df.iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("基线期风险", f"{top_mr['base_rate']} {res.unit}", f"{base_start} ~ {base_end}")
c2.metric("异动期风险", f"{top_mr['curr_rate']} {res.unit}", f"{top_mr['total_delta']:+.2f} {res.unit}", delta_color="inverse")
c3.metric("Oaxaca 主导因素", top_mr["dominant_driver"].split(" ")[0], f"Mix {top_mr['mix_effect']:+.2f} / Rate {top_mr['rate_effect']:+.2f}")
top_slice = res.root_causes_df.iloc[0]
c4.metric("Top 1 根因切片", f"{top_slice['维度']}={top_slice['切片值']}", f"贡献 {top_slice['对大盘贡献']:+.2f} {res.unit}", delta_color="inverse")

tab1, tab2, tab3, tab4 = st.tabs([
    "🧭 Agent 排查轨迹与归因可视化",
    "🔬 多维根因下钻 & 特征 CSI",
    "🛡️ 应急收紧策略仿真",
    "📄 自动化排查日报 & LLM 追问",
])

with tab1:
    st.subheader("🧠 Agent 自动化排查推理链 (Plan → Tool Calls → Observation)")
    for step in res.trace:
        with st.expander(f"Step {step.step_no} · 调用工具 `{step.tool_name}` — {step.observation_summary}", expanded=(step.step_no <= 3)):
            st.markdown(f"- **Agent 思考**：{step.thought}")
            st.markdown(f"- **工具参数**：`{step.tool_args}`")
            st.markdown(f"- **工具返回**：{step.observation_summary}")

    col_l, col_r = st.columns([3, 2])
    with col_l:
        m = res.monthly_df
        anom = m[m["is_anomaly"]]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=m[cfg["ym_col"]], y=m["risk_rate"], mode="lines+markers", name=f"月度风险 ({res.unit})", line=dict(color="#4C78A8", width=2.5)))
        fig.add_trace(go.Scatter(x=anom[cfg["ym_col"]], y=anom["risk_rate"], mode="markers", name="自动捕获异动月", marker=dict(color="#E45756", size=11, symbol="diamond")))
        fig.update_layout(title="月度风险趋势与滚动 Z-Score 自动异动告警", height=360, xaxis_title="自然月", yaxis_title=f"风险指标 ({res.unit})")
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        fig2 = go.Figure(go.Bar(
            x=["结构效应 (Mix)", "质量效应 (Rate)", "交叉项 (Inter)", "总变化 (Delta)"],
            y=[top_mr["mix_effect"], top_mr["rate_effect"], top_mr["interaction"], top_mr["total_delta"]],
            marker_color=["#F58518", "#E45756", "#90A4AE", "#2E7D32"],
            text=[f"{v:+.2f}" for v in [top_mr["mix_effect"], top_mr["rate_effect"], top_mr["interaction"], top_mr["total_delta"]]],
            textposition="outside",
        ))
        fig2.update_layout(title=f"Oaxaca 结构 vs 质量归因拆解 ({top_mr['dimension']})", height=360, yaxis_title=f"贡献 ({res.unit})")
        st.plotly_chart(fig2, use_container_width=True)

with tab2:
    st.subheader("🎯 多维根因下钻明细（按对大盘风险抬升贡献降序）")
    st.dataframe(res.root_causes_df.head(15), use_container_width=True, hide_index=True)

    st.subheader("📡 核心风控特征 CSI 漂移监控")
    st.dataframe(res.csi_df, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("⚡ 应急策略收紧仿真（自动针对 Top 高危切片）")
    st.dataframe(res.actions_df, use_container_width=True, hide_index=True)
    st.info("💡 业务决策提示：优先采用**「交叉收紧」**方案——往往仅牺牲极少通过率/GMV，即可精准斩断高危叠加风险。")

with tab4:
    st.download_button(
        label="⬇️ 一键下载 Markdown 风控异动排查日报",
        data=res.report_md.encode("utf-8"),
        file_name=f"{scenario}_anomaly_daily_report.md",
        mime="text/markdown",
    )
    st.markdown(res.report_md)

    st.divider()
    st.subheader("💬 基于工具证据的自然语言追问（可选接入 LLM）")
    user_q = st.text_input("输入你想追问风控 Agent 的问题", placeholder="例如：请用 3 句话向风控总监汇报本次异动的根因和明天早上最优先执行的 1 个动作。")
    if st.button("发送追问") and user_q:
        if not api_key:
            st.warning("当前为纯离线零幻觉模式。如需自然语言多轮问答，请在左侧边栏填入 OpenAI / DeepSeek / 通义千问等兼容 API Key。")
        else:
            with st.spinner("正在基于确定性工具证据生成高管级回复..."):
                try:
                    resp = requests.post(
                        f"{api_base.rstrip('/')}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json={
                            "model": model_name,
                            "messages": [
                                {"role": "system", "content": "你是资深金融风控策略专家。严格基于以下工具链计算出的真实风控异动日报回答问题，严禁编造任何未出现的数字。"},
                                {"role": "user", "content": f"【风控异动排查日报】\n{res.report_md}\n\n【用户问题】\n{user_q}"},
                            ],
                            "temperature": 0.2,
                        },
                        timeout=45,
                    )
                    resp.raise_for_status()
                    ans = resp.json()["choices"][0]["message"]["content"]
                    st.success("Agent 回复：")
                    st.markdown(ans)
                except Exception as e:
                    st.error(f"LLM 调用失败：{e}")
