# AI + 风控大盘异动自动归因与应急策略推演 Agent (Risk Copilot)

面向**金融风控策略 / 业务风控 / AI + 风控**岗位，复用项目一（Lending Club 33.6 万笔信贷）与项目二（Sparkov 185 万笔交易反欺诈）真实数据，构建一套**“零幻觉、工具驱动（Tool-Use）”的风控大盘异动自动排查 Agent**。

## 核心能力闭环（Plan → Tool Calls → Action Simulation → Report）

1. **自动异动监控（Anomaly Detection）**：基于滚动控制图（Z-Score + 基线偏离）自动捕获信贷坏账率飙升或支付欺诈率突袭窗口。
2. **结构效应 vs 质量效应拆解（Mix Effect vs Rate Effect）**：数学量化大盘恶化究竟源于“客群结构变差（如长周期/高危渠道放量）”还是“同类客群本身风险恶化”。
3. **多维下钻贡献度定位（Root-Cause Drill-Down）**：自动遍历期限、用途、地区、时段、类目、金额带等维度，按风险贡献度（bps / %）锁定 Top 3 根因切片。
4. **特征漂移诊断（Feature CSI Monitor）**：自动扫描核心风控特征 CSI，判断是否存在客群画像漂移。
5. **应急策略仿真（Emergency Action Simulator）**：针对定位出的根因切片，自动仿真收紧方案的**降险幅度 vs 通过率/GMV 损耗**，一键输出《风控大盘异动排查与应急处置日报》。
6. **双模式运行**：默认**离线零幻觉工具引擎**开箱即用，同时支持接入任意 OpenAI 兼容 API（DeepSeek / Qwen / GPT 等）进行深度自然语言追问与总结。
