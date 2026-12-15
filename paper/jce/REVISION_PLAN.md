# JCE 修订计划（对照审稿式意见）

**原则：** 先改清锁定叙事与同一基准比较（#3、#4），重跑 GBSG 主分析（#1），再补模拟（#2）；#5–#7 随正文一并改。

---

## #3 预先锁定主结论（先改写，不重跑）

**事实（来自 protocol lock / 归档表）：**

| 角色 | 是谁 |
|------|------|
| 锁定 incumbent | Cal-NLL 在 \{LR, GBM\}+isotonic 中选出的 **GBM** |
| 锁定拒绝对象 | **challenger / routing stack**（非整模 NPI→GBM） |
| 锁定统计量 | 无 COHORT 重锁后 $U_{\mathrm{Boot}}{=}{-}0.001$，未过 $\gamma{=}0.01$ → **拒绝用 challenger 替换 incumbent 决策**（旧 COHORT 时代锁为 $+0.021$，同样 refuse） |
| 随后动作 | 对 **GBM incumbent** 做 recalibrate-then-reaudit → Keep |

**易混点：** 正文写 “METABRIC GBM was refused” 像是 GBM 自己被拒。应改为：

> Under the locked rule, GBM was the incumbent; the certificate gate refused the challenger stack ($U{=}{-}0.001$). After one Platt recalibration of that incumbent, the re-audit kept GBM.

整模 REPLACE（NPI vs GBM）是 **post hoc**（见 `protocol_amendments`），不得写成锁定主结论。

---

## #4 重校准 vs 换模型：同一 incumbent

**现状问题（Table recal_vs_replace）：**

- Recalibrate：GBM-isotonic → GBM-Platt  
- Replace：NPI-Platt → GBM-Platt  

起点不同，不能直接比“哪条路更好”。

**改正（两条平行、各自 internally consistent）：**

1. **从 GBM-isotonic 出发（贴近锁定 ML incumbent）**  
   - Recalibrate：GBM-isotonic → GBM-Platt  
   - Replace：GBM-isotonic → best locked challenger / specialist（或 post hoc 明确的统一 challenger）  
2. **从 NPI-isotonic 出发（临床 incumbent，exploratory）**  
   - Recalibrate：NPI-isotonic → NPI-Platt  
   - Replace：NPI-isotonic → GBM-Platt（同一特征政策写明）

主表只保留 **同一起点** 的对比；跨起点的旧行删掉或降为脚注。

---

## #1 GBSG：IPCW / 生存作主分析

**问题：** 删掉 60 月前删失后事件率 ≈0.70，而 KM 累积事件 ≈0.51 → complete-case 偏高。

**主分析改为（重跑 `scripts/external_rotterdam_gbsg_replace.py` 及表）：**

1. 保留全队列时间/事件；证书/测试划分在 **全 GBSG** 上做（或按入组分层），不用“先删删失再划分”作主路径。  
2. 评分用 **IPCW 加权 NLL**（已知标签；$w=1/\hat G(\min(T,\tau))$），报告加权 $\Delta$NLL、$U_{\mathrm{Boot}}$、REPLACE。  
3. 并列报告：KM 60 月事件率、complete-case 事件率、IPCW 有效样本量。  
4. Complete-case 降为敏感性。  
5. 重写 Table `external_gbsg` / `external_gbsg_supp` 与相关 Discussion。

可选增强（若篇幅允许）：离散时间或 Cox/相对风险框架下的校准，但仍以 IPCW-NLL 门控为主以保持与 METABRIC 门控同度量。

---

## #2 模拟研究设计（提高接收机会的核心增量）

### 目的

回答：在何种 $(n,\mu,\gamma,\pi,\sigma)$ 下，证书门控的 **错误放行率**（false authorize：$\mu\ge 0$ 或 $\mu>-\gamma$ 仍 REPLACE）与 **效能**（true authorize：$\mu\le -\gamma-\delta$）各是多少——而不依赖单次 METABRIC 实现。

### 数据生成（主方案：配对 regret 直接模拟）

不重训整模，以锁定门控的充分统计量为目标：

$$
d_i=\ell_{\mathrm{chall},i}-\ell_{\mathrm{inc},i},\quad
\bar d=\tfrac1n\sum d_i,\quad
U=\text{bootstrap }(1-\alpha)\text{ quantile of }\bar d^*.
$$

Authorize iff $U<-\gamma$.

1. 抽 $d_i\sim F$（默认 $N(\mu,\sigma^2)$；敏感性：经验残差平移、混合分布、有偏倚的重尾）。  
2. 默认 $\sigma$ 锚定 METABRIC Platt-NPI 证书残差（约 0.3 量级，以锁定输出为准）。  
3. 事件率 $\pi$ 进入第二层（见下）时再生成标签。

### 因子（全因子或 LHS）

| 因子 | 水平（初稿） |
|------|----------------|
| $n$ | 100, 200, 330, 500, 1000, 5000, 30000 |
| $\mu$ | $+0.02,+0.01,0,-0.005,-0.01,-0.012,-0.015,-0.02,-0.03$ |
| $\gamma$ | 0, 0.005, 0.01, 0.02 |
| $\sigma$ | 0.2, 0.3, 0.4（或经验 $\sigma$） |
| 残差律 | Gaussian / 经验 bootstrap / 10% 污染 |

Monte Carlo：$R\ge 2000$ / cell；bootstrap $B=1000$；种子固定可复现。

### 第二层（回答事件率；可选但建议做）

生成 $(X,T,E)$ 或直接生成 $(p_{\mathrm{inc}},p_{\mathrm{chall}},Y)$：

- 事件率 $\pi\in\{0.15,0.30,0.50,0.70\}$  
- 控制可分性使 $E[d]\approx\mu$  
- 比较：complete-case 二元 NLL 门控 vs IPCW-NLL 门控（呼应 #1）

### 报告指标

- **Type I / 错误放行：** $P(\mathrm{Authorize}\mid \mu\ge 0)$；$P(\mathrm{Authorize}\mid \mu>-\gamma)$（margin 外的有害/不足改进）  
- **Power：** $P(\mathrm{Authorize}\mid \mu=-\gamma-\delta)$，$\delta\in\{0.002,0.005,0.01\}$  
- **与公式 (1) 对照：** 正态近似效能曲线叠在模拟点上  
- **Certificate 再利用：** 同证书先做 slope 触发 recalibration、再 REPLACE 的两步规则下，经验 FWER（呼应 #5）  
- 主图：power / false-authorize vs $n$，分面 $\gamma$；附表：$\pi$ 与 IPCW

### 与 METABRIC 的衔接

用锁定 $\hat\mu,\hat\sigma,n{=}327,\gamma{=}0.01$ 标出经验操作点，说明 “6/200 re-splits”（无 COHORT）与模拟功率量级一致——个案是例证，模拟给范围。

### 与 Riley / closed testing（#6）

- **Riley et al.：** 并列计算“精确估计校准斜率 / O/E / C-statistic / net benefit”所需 $n$（Riley 2021 *Stat Med*；BMJ 2024 系列），说明证书门控的 $n$ 针对的是 **配对 NLL 决策误差**，不是验证报告精度；两者问题不同、数字不可互相替代。  
- **Closed testing：** 在同一 METABRIC 划分上跑 Vergouwe/Janssen 式 closed testing（keep / recalibrate / revise），报告与证书门控的一致/不一致率（主文一小表或 Supplement）。

### 交付物

- `scripts/simulate_certificate_gate.py`  
- `outputs/gate_sim/summary.json`  
- `paper/tables/gate_sim_power.tex`, `gate_sim_typeI.tex`  
- 主文 Methods 一小节 + Results 一图一表；细节进 Supplement  

**工作量估计：** 配对-$d$ 层 1–2 天可出主图；IPCW/事件率层 + closed testing 再 2–4 天。

---

## #5 数据切分

正文必须写明：

1. 为何用随机四分割（方法学审计需要独立 Cal / Cert / Test；承认 Steyerberg & Harrell 2016 JCE 对随机拆分的批评）。  
2. 时间/中心拆分不可得（公开队列限制）。  
3. Certificate 再利用：slope 诊断 → recalibrate → 同证书 re-audit 的 **多重使用误差**；用 #2 的两步模拟给经验错误率；敏感性：re-audit 换独立第二证书（若 $n$ 够）或仅报告 test。  
4. 200 re-splits 是稳定性检查，非独立试验。

---

## #6 增量贡献（写作）

一句话定位：

> Closed testing 在更新类上做家族错误率控制；Riley 等方法解决验证**精度**样本量；本门控解决在锁定 margin 下是否**授权替换**，并处理 isotonic clipping 与 recalibrate-then-reaudit。同数据 closed testing 对照 + 模拟标定操作特征是相对个案研究的增量。

---

## #7 TRIPOD 基本报告

主文或 Supplement 必加：

- METABRIC 源队列 $N$、horizon-evaluable $N{=}2185$、事件数/率  
- 基线特征表（按事件分层）  
- 纳排 / 四分割流程图（Figure）  
- 与 TRIPOD+AI 条目交叉引用（checklist 已有则对准）

---

## 建议执行顺序

| 步 | 内容 | 依赖重跑？ |
|----|------|------------|
| A | 改写 #3 锁定叙事；拆开 post hoc REPLACE | 否 |
| B | 重做 #4 同 incumbent 对比表 | 是（METABRIC 对比） |
| C | #1 GBSG IPCW 主分析 + 新 Table | 是 |
| D | #7 基线表 + flowchart | 部分 |
| E | #2 模拟 + 主文一节 | 是 |
| F | #5–#6 切分辩护、Riley/closed testing | 部分 |

**先写模拟设计：是（本文档 #2）。先动手改：A（#3）可立即改正文。**
